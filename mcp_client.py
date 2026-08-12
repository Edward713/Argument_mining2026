import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / "config.env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)
else:
    load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY non trovata."
    )


MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
SERVER_FILE = Path(
    os.getenv("MCP_SERVER_FILE", str(BASE_DIR / "mcp_server.py"))
).expanduser().resolve()

seen_calls = set() 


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
  di una sentenza e non specifica una catena, usa
  get_chain_elements con chain="".
- Se l'utente specifica una catena, passa quella catena.
- Non chiamare get_metadata per recuperare elementi argomentativi.
4. Per relazioni di supporto/attacco: usa get_relations.
5. Per domande su TUTTE LE SENTENZE DI UN GIUDICE: usa find_cases_by_judge.
6. Per domande su TUTTE LE SENTENZE PERTINENTI A UN ARGOMENTO: usa search_cases_by_topic.
7. Usa search_semantic_topic SOLO come fallback per domande concettuali quando nessun tool strutturato è sufficiente.

REGOLE:
- Quando l'utente chiede solo gli identificativi delle premesse, chiama
  get_chain_premises con include_text=false.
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
"""


def _schema_to_dict(schema):
    """Per ottenere dict dall'SDK."""
    if schema is None:
        return {"type": "object", "properties": {}}

    if isinstance(schema, dict):
        return schema

    if hasattr(schema, "model_dump"):
        return schema.model_dump(exclude_none=True)

    if hasattr(schema, "dict"):
        return schema.dict(exclude_none=True)

    try:
        return json.loads(schema.model_dump_json(exclude_none=True))
    except Exception:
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


def extract_text_from_mcp_result(result):
    """Estrae testo e segnala errori MCP"""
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


def get_function_calls(response):
    """Restituisce tutte le function call presenti nella risposta corrente"""
    calls = []

    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            fn_call = getattr(part, "function_call", None)
            if fn_call is not None and getattr(fn_call, "name", None):
                calls.append(fn_call)

    return calls


async def handle_function_calls(response, session, chat):
    """
    Esegue tutte le function call richieste dal modello e reinvia i risultati
    in un singolo messaggio di tool response.
    """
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

            print(
                f"\n[LLM -> MCP] {tool_name}({tool_args})",
                flush=True,
            )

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
                print("[CLIENT] Chiamata duplicata bloccata.", flush=True)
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

            print(
                f"[MCP -> LLM] {tool_name}: {len(output)} token",
                flush=True,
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


async def main():
    if not SERVER_FILE.exists():
        raise FileNotFoundError(
            f"Server MCP non trovato: {SERVER_FILE}"
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    server_env = dict(os.environ)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_FILE)],
        env=server_env,
    )

    print("[CLIENT] Connessione al server MCP...", flush=True)

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_response = await session.list_tools()
            mcp_tools = list(tools_response.tools)

            if not mcp_tools:
                raise RuntimeError("Il server MCP non mostra alcun tool.")

            gemini_tools = build_gemini_tools(mcp_tools)

            chat = client.chats.create(
                model=MODEL_NAME,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=gemini_tools,
                ),
            )

            print("\n=== Dataset Demosthenes ===")
            print("Scrivi 'exit' per uscire.\n")

            while True:
                user_input = input("Utente: ").strip()

                if user_input.lower() in {"exit", "quit"}:
                    break

                if not user_input:
                    continue

                try:
                    response = chat.send_message(user_input)
                    response = await handle_function_calls(
                        response, session, chat
                    )
                    print(
                        f"\nAgente Gemini: {response.text}\n"
                        + "-" * 60,
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"\n[ERROR] {type(exc).__name__}: {exc}\n"
                        + "-" * 60,
                        flush=True,
                    )


if __name__ == "__main__":
    asyncio.run(main())
