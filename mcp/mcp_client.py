# Client MCP per chat legale e classificazione RAG in base a Gemini e tool del server
import asyncio
import argparse
import json
import os
import sys
from pathlib import Path

# Moduli del progetto nella cartella superiore
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from rag_mod.rag_smart import SINGLE_PASS, STRATEGIES
from rag_mod.rag_classifier import RETRIEVAL_TOOL, classify_with_rag
from rag_config import GEMINI_API_KEY, MODEL_NAME


SERVER_FILE = Path(
    os.getenv("MCP_SERVER_FILE", str(Path(__file__).resolve().with_name("mcp_server.py")))
).expanduser().resolve()

SYSTEM_INSTRUCTION = """
Sei l'agente legale del corpus Demosthenes.

Obbligatorio:
1. Per giudici, parti, anno o identificativi/nome di UNA sentenza: usa get_metadata.
2. Se il nome è ambiguo: usa list_cases e poi get_metadata.
3. "Per elementi di una catena argomentativa usa get_chain_elements. "
"Per le PREMESSE usa kind='prem'. "
"Per le CONCLUSIONI usa kind='conc'. "
"Se l'utente chiede solo gli identificativi, usa include_text=false. "
"Se chiede anche il testo, usa include_text=true. "
- Se l'utente chiede tutte le premesse o tutte le conclusioni
  di una sentenza e non specifica una catena, usa get_document_elements.
- Se l'utente specifica una catena, passa quella catena.
- Non chiamare get_metadata per recuperare elementi argomentativi.
4. Per relazioni di supporto/attacco: usa get_relations.
5. Per domande su TUTTE LE SENTENZE DI UN GIUDICE: usa find_cases_by_judge.
6. Per domande su TUTTE LE SENTENZE PERTINENTI A UN ARGOMENTO: usa search_cases_by_topic.
7. Usa search_semantic_topic SOLO come fallback per domande concettuali quando nessun tool strutturato è sufficiente.

REGOLE:
- Quando l'utente chiede solo gli identificativi delle premesse, chiama
  get_chain_elements con include_text=false se specifica la catena;
  altrimenti get_document_elements con kind='prem' e include_text=false.
- Quando l'utente chiede anche il testo delle premesse, usa include_text=true.
- Non chiedere al tool campi che l'utente non ha richiesto.
- Non ripetere informazioni già presenti nel risultato del tool.
- Non duplicare chiamate già eseguite.
- Non inventare dati che non sono presenti nei risultati MCP.
- Per richieste che chiedono tutti gli elementi di un documento
  (es. tutte le conclusioni o tutte le premesse), usa
  get_document_elements. Non usare get_chain_elements senza
  una catena specifica.

- Usa get_chain_elements solo quando l'utente specifica una
  particolare catena.

- Non ripetere una chiamata MCP con gli stessi argomenti.

- Per una richiesta document-level semplice, dopo aver ricevuto
  il risultato del tool rispondi direttamente all'utente senza
  effettuare ulteriori chiamate MCP.

Non usare la ricerca semantica generica per metadati, giudici o ricerche
multi-documento per argomento.
Per classificare un testo nuovo invita a usare /classify TESTO, /type TESTO
oppure /scheme TESTO: attivano la modalità RAG few-shot isolata dalla chat.
"""


# Converte uno schema SDK in dict
def _schema_to_dict(schema):
    if schema is None:
        return {"type": "object", "properties": {}}

    if isinstance(schema, dict):
        return schema

    if hasattr(schema, "model_dump"):
        return schema.model_dump(exclude_none=True)

    return {"type": "object", "properties": {}}


def build_gemini_tools(mcp_tools):
    declarations = []

    for tool in mcp_tools:
        schema = _schema_to_dict(getattr(tool, "inputSchema", None))
        declarations.append(
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description or "",
                parameters=schema,
            )
        )

    return [types.Tool(function_declarations=declarations)]


# Estrae il payload JSON da un risultato MCP
def decode_tool(result):
    raw = "\n".join(c.text for c in result.content if c.type == "text")
    if getattr(result, "isError", False):
        raise RuntimeError("Errore MCP nel recupero degli esempi: " + raw)
    data = json.loads(raw)
    if not data.get("ok"):
        raise RuntimeError(data.get("message", "Recupero esempi fallito."))
    return data


# Adattatore MCP per il retriever RAG
def mcp_retriever(session):
    async def retrieve(arguments):
        return decode_tool(await session.call_tool(RETRIEVAL_TOOL, arguments))
    return retrieve


# Estrae testo e segnala eventuali errori MCP
def extract_text_from_mcp_result(result):
    chunks = []

    for content in getattr(result, "content", []) or []:
        if getattr(content, "type", None) == "text":
            chunks.append(getattr(content, "text", ""))

    text = "\n".join(x for x in chunks if x)

    if getattr(result, "isError", False):
        return json.dumps(
            {
                "ok": False,
                "error": "MCP_TOOL_ERROR",
                "message": text or "Il tool ha restituito un errore.",
            },
            ensure_ascii=False,
        )

    return text or json.dumps(
        {"ok": True, "message": "Il tool non ha restituito testo."},
        ensure_ascii=False,
    )


# Restituisce le function call della risposta corrente
def get_function_calls(response):
    calls = []

    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            fn_call = getattr(part, "function_call", None)
            if fn_call is not None and getattr(fn_call, "name", None):
                calls.append(fn_call)

    return calls


# Esegue le function call richieste dal modello via MCP
async def handle_function_calls(response, session, chat):
    max_rounds = 8
    seen_calls = set()

    for _ in range(max_rounds):
        calls = get_function_calls(response)

        if not calls:
            return response

        response_parts = []

        for fn_call in calls:
            tool_name = str(fn_call.name)
            tool_args = dict(fn_call.args or {})

            call_key = (
                tool_name,
                json.dumps(tool_args, sort_keys=True, ensure_ascii=False),
            )

            if call_key in seen_calls:
                output = json.dumps(
                    {
                        "ok": False,
                        "error": "DUPLICATE_TOOL_CALL",
                        "message": (
                            "Questa identica chiamata è già stata eseguita. "
                            "Non ripeterla: usa il risultato precedente e rispondi all'utente."
                        ),
                    },
                    ensure_ascii=False,
                )
            else:
                seen_calls.add(call_key)
                try:
                    mcp_result = await session.call_tool(tool_name, tool_args)
                    output = extract_text_from_mcp_result(mcp_result)
                except Exception as exc:
                    output = json.dumps(
                        {
                            "ok": False,
                            "error": "MCP_CALL_EXCEPTION",
                            "tool": tool_name,
                            "message": str(exc),
                        },
                        ensure_ascii=False,
                    )

            response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={"result": output},
                )
            )

        response = chat.send_message(response_parts)

    raise RuntimeError(
        "Numero massimo di round di calling superato. "
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Demosthenes MCP e RAG dynamic few-shot")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--classify", metavar="TESTO", help="Classifica un testo")
    inputs.add_argument("--text-file", type=Path, help="Legge il testo da file UTF-8")
    parser.add_argument("--task", choices=["element", "type", "scheme"], default="element")
    parser.add_argument("--exclude-doc", default="", help="Documento da escludere")
    parser.add_argument("--holdout-fold", type=int, choices=range(1, 6),
                        default=int(os.getenv("RAG_HOLDOUT_FOLD", "5")))
    parser.add_argument("--rag-strategy", choices=list(STRATEGIES),
                        default=(os.getenv("RAG_STRATEGY") or "hybrid").strip().lower(),
                        help="Strategia: hybrid, adaptive o cascade")
    parser.add_argument("--rag-searches", type=int, choices=range(1, 4), default=None,
                        help="Ricerche max (default: 2 hybrid, 1 altrimenti)")
    parser.add_argument("--rag-examples", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--rag-min-examples", type=int, choices=range(1, 11), default=3,
                        help="Min esempi con vicini concordi")
    parser.add_argument("--rag-gate-precision", type=float,
                        default=float(os.getenv("RAG_GATE_PRECISION", "0.97")),
                        help="Precisione minima del gate (cascade)")
    parser.add_argument("--rag-marker-bias", type=float,
                        default=(float(os.environ["RAG_MARKER_BIAS"])
                                 if os.getenv("RAG_MARKER_BIAS") else None),
                        help="Peso MarkerOverlapScore per scheme")
    parser.add_argument("--rag-context-bytes", type=int, default=12000)
    parser.add_argument("--output", type=Path, help="Salva risultato JSON")
    args = parser.parse_args()
    if not 512 <= args.rag_context_bytes <= 48000:
        parser.error("--rag-context-bytes deve essere tra 512 e 48000")
    if args.rag_strategy not in STRATEGIES:
        parser.error("RAG_STRATEGY deve essere hybrid, adaptive oppure cascade")
    if not 0.5 <= args.rag_gate_precision <= 1:
        parser.error("--rag-gate-precision deve essere tra 0.5 e 1")
    if args.rag_marker_bias is not None and not 0 <= args.rag_marker_bias <= 5:
        parser.error("--rag-marker-bias deve essere tra 0 e 5")
    if args.rag_searches is None:
        args.rag_searches = 1 if args.rag_strategy in SINGLE_PASS else 2
    return args


async def main(args=None):
    args = args or parse_args()
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY non trovata. Impostala in config.env o nell'ambiente.")
    if not SERVER_FILE.exists():
        raise FileNotFoundError(
            f"Server MCP non trovato: {SERVER_FILE}"
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    server_env = dict(os.environ)
    server_env["RAG_HOLDOUT_FOLD"] = str(args.holdout_fold)
    server_env["RAG_MAX_EXAMPLES"] = str(args.rag_examples)
    server_env["RAG_MAX_CONTEXT_BYTES"] = str(args.rag_context_bytes)
    server_env["RAG_STRATEGY"] = args.rag_strategy
    server_env["RAG_MIN_EXAMPLES"] = str(args.rag_min_examples)
    server_env["RAG_GATE_PRECISION"] = str(args.rag_gate_precision)
    server_env["RAG_MARKER_BIAS"] = ("" if args.rag_marker_bias is None
                                     else str(args.rag_marker_bias))

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_FILE)],
        env=server_env,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_response = await session.list_tools()
            mcp_tools = list(tools_response.tools)

            if not mcp_tools:
                raise RuntimeError("Il server MCP non mostra alcun tool.")

            async def classify(text, task):
                result = await classify_with_rag(
                    client, mcp_retriever(session), MODEL_NAME,
                    text, task=task, exclude_doc_id=args.exclude_doc,
                    max_searches=args.rag_searches, top_k=args.rag_examples,
                    max_context_bytes=args.rag_context_bytes,
                    compact=args.rag_strategy in SINGLE_PASS,
                    use_gate=args.rag_strategy == "cascade")
                rendered = json.dumps(result, ensure_ascii=False, indent=2)
                print(rendered, flush=True)
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(rendered + "\n", encoding="utf-8")

            if args.classify is not None or args.text_file is not None:
                text = (args.text_file.read_text(encoding="utf-8-sig")
                        if args.text_file else args.classify)
                await classify(text, args.task)
                return

            # La chat QA resta separata dalla classificazione few-shot
            gemini_tools = build_gemini_tools(
                [t for t in mcp_tools if t.name != "retrieve_training_examples"])

            chat = client.chats.create(
                model=MODEL_NAME,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=gemini_tools,
                ),
            )

            print(f"Demosthenes ({args.rag_strategy}, fold={args.holdout_fold}) | "
                  "/classify | /type | /scheme TESTO | exit")

            while True:
                user_input = input("Utente: ").strip()

                if user_input.lower() in {"exit", "quit"}:
                    break

                if not user_input:
                    continue

                try:
                    command, _, text = user_input.partition(" ")
                    tasks = {"/classify": "element", "/type": "type", "/scheme": "scheme"}
                    if command in tasks:
                        await classify(text.strip(), tasks[command])
                        continue
                    response = chat.send_message(user_input)
                    response = await handle_function_calls(
                        response, session, chat
                    )
                    print(f"\n{response.text}\n", flush=True)
                except Exception as exc:
                    print(f"[ERROR] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
