# CLI per classificazione da terminale. 
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from google import genai

from rag_mod.rag_classifier import classify_with_rag, local_retrieve
from rag_config import GEMINI_API_KEY, MODEL_NAME, dataset_dir
from rag_mod.rag_smart import SINGLE_PASS, STRATEGIES, make_retriever


TASKS = {"/classify": "element", "/type": "type", "/scheme": "scheme"}


# Legge le opzioni da terminale e controlla che i valori siano validi
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Demosthenes RAG few-shot")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--classify", metavar="TESTO", help="Classifica un testo")
    inputs.add_argument("--text-file", type=Path, help="Legge il testo da file UTF-8")
    parser.add_argument("--task", choices=["element", "type", "scheme"], default="element")
    parser.add_argument("--exclude-doc", default="", help="Documento da escludere")
    parser.add_argument("--holdout-fold", type=int, choices=range(1, 6),
                        default=int(os.getenv("RAG_HOLDOUT_FOLD", "5")))
    parser.add_argument("--rag-strategy", choices=list(STRATEGIES),
                        default=(os.getenv("RAG_STRATEGY") or "hybrid").strip().lower(),
                        help="Strategia: hybrid o cascade")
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
    parser.add_argument("--no-rag-type-markers", dest="rag_type_markers", action="store_false",
                        help="Cascade senza regex type nel retrieval e definizioni type nel prompt")
    parser.add_argument("--output", type=Path, help="Salva risultato JSON")
    args = parser.parse_args(argv)
    if not 512 <= args.rag_context_bytes <= 48000:
        parser.error("--rag-context-bytes deve essere tra 512 e 48000")
    if args.rag_strategy not in STRATEGIES:
        parser.error("RAG_STRATEGY deve essere hybrid oppure cascade")
    if not 0.5 <= args.rag_gate_precision <= 1:
        parser.error("--rag-gate-precision deve essere tra 0.5 e 1")
    if args.rag_marker_bias is not None and not 0 <= args.rag_marker_bias <= 5:
        parser.error("--rag-marker-bias deve essere tra 0 e 5")
    return args


# Carica i dati del dataset e prepara il motore che cerca gli esempi
def build_retriever(args):
    from pre_agent import prepare_agent_data
    folder = dataset_dir()
    df, embedding_model, _docs, embeddings, semantic = prepare_agent_data(folder)
    if df.empty:
        raise RuntimeError(f"Dataset vuoto: nessun JSON trovato in '{folder}'.")
    print(f"[RAG] {len(df)} ann, {df['doc_id'].nunique()} doc, sem={'ON' if semantic else 'OFF'}",
          file=sys.stderr, flush=True)
    return make_retriever(
        df, embedding_model, embeddings, semantic,
        holdout_fold=args.holdout_fold, max_examples=args.rag_examples,
        max_context_bytes=args.rag_context_bytes, strategy=args.rag_strategy,
        min_examples=args.rag_min_examples,
        pool_size=int(os.getenv("RAG_POOL_SIZE", "15")),
        gate_precision=args.rag_gate_precision,
        marker_bias=args.rag_marker_bias,
        type_markers=args.rag_type_markers and args.rag_strategy == "cascade")


# Classifica un testo, stampa il JSON e se richiesto lo salva su file
def classify(client, retriever, args, text, task):
    result = asyncio.run(classify_with_rag(
        client, local_retrieve(retriever), MODEL_NAME, text, task=task,
        exclude_doc_id=args.exclude_doc,
        top_k=args.rag_examples, max_context_bytes=args.rag_context_bytes,
        compact=args.rag_strategy in SINGLE_PASS,
        use_gate=args.rag_strategy == "cascade",
        codebook=["type"] if args.rag_type_markers and args.rag_strategy == "cascade" else False))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return result


def main(argv=None):
    args = parse_args(argv)
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY non trovata. Impostala in config.env o nell'ambiente.")
    client = genai.Client(api_key=GEMINI_API_KEY)
    retriever = build_retriever(args)

    if args.classify is not None or args.text_file is not None:
        text = (args.text_file.read_text(encoding="utf-8-sig")
                if args.text_file else args.classify)
        classify(client, retriever, args, text, args.task)
        return

    print(f"RAG ({args.rag_strategy}, fold={args.holdout_fold}) | "
          "/classify | /type | /scheme TESTO | exit")
    while True:
        user_input = input("Utente: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        command, _, text = user_input.partition(" ")
        if command not in TASKS or not text.strip():
            print("Comandi: /classify TESTO | /type TESTO | /scheme TESTO")
            continue
        try:
            classify(client, retriever, args, text.strip(), TASKS[command])
        except Exception as exc:
            print(f"[ERROR] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
