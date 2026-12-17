"""Configurazione finale e sistema ibrido della tesi, con Gemini o con un altro modello.

Non modifica nessun file del progetto: riusa ablation/ablation_nolabelgate.py e, per l'ibrido, sostituisce a run
time solo la decisione su quali etichette sono già fissate, prendendola dal classificatore senza LLM
(results/nollm_predictions.jsonl).

ATTENZIONE: la configurazione finale della tesi è quella SENZA contesto della sentenza, che si ottiene con
--senza-contesto. Senza l'opzione viene eseguita la variante con il contesto (braccio batch_context), provata
nell'ablazione e non adottata.

Comandi (dalla cartella demosthenes)
  pipeline   la configurazione finale su tutti i passaggi (solo LLM)
  ibrido     il sistema ibrido: il locale decide le etichette sicure, il LLM solo quelle nella banda
             (con --tetto anche la regola del tetto umano di tetto.py)
  campione   il braccio batch_context sui 150 passaggi dell'ablazione (stesso file e stessa base dell'ablazione)

Nell'ibrido il componente LLM è la configurazione finale: stesso prompt, etichette degli esempi, codebook, indizi e
filtro su Class. In più il prompt riceve, per ogni passaggio, le etichette fissate dal locale (decided) e le
probabilità locali delle etichette incerte (gate_p). prior_filter e recupero di Itpr restano spenti, come nella
configurazione finale: il LLM decide solo le etichette incerte.

Esempi (le esecuzioni della tesi)
  # sempre prima un --dry-run: conta passaggi e chiamate senza usare l'API
  python router_study/finale.py pipeline --senza-contesto --tasks type --limit 0 --dry-run
  python router_study/finale.py pipeline --senza-contesto --tasks type --limit 0 --output results/finale_gemini_type.jsonl
  python router_study/finale.py ibrido --senza-contesto --band 0.3 --tetto --tasks scheme type --limit 0 \\
      --output results/ibrido_gemini.jsonl
  # stesso sistema con un altro modello (chiave del provider in config.env, vedi altro_llm.py)
  python router_study/finale.py --provider nvidia --model minimaxai/minimax-m3.1-flash ibrido --senza-contesto \\
      --band 0.3 --tetto --tasks scheme type --limit 0 --concurrency 1 --min-interval 2 --output results/ibrido_minimax.jsonl
Un run interrotto riprende dai passaggi già presenti nell'output con lo stesso modello.
"""
import argparse
import asyncio
import atexit
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

ARM = "batch_context"   # variante con il contesto della sentenza (non adottata nella tesi)
ARM_SENZA_CONTESTO = "base"   # configurazione finale della tesi (--senza-contesto)


def split_labels(rec, labels, band, allowed=None):
    """Which labels are locked present / locked absent / left to the LLM for one passage.
    rec: local prediction (nollm_predictions.jsonl record); labels: labels admitted by the task;
    allowed: labels the ceiling rule still sends to the LLM (None = no ceiling rule)."""
    p = {l: float(q) for l, q in rec["probabilities"].items() if l in labels}
    present = {l for l, q in p.items() if q >= 1 - band}
    absent = {l for l, q in p.items() if q <= band}
    uncertain = set(p) - present - absent
    held = set()
    if allowed is not None:
        held = {l for l in uncertain if l not in allowed}  # already at the human ceiling: keep the local decision
        present |= {l for l in held if l in rec["labels"]}
        absent |= {l for l in held if l not in rec["labels"]}
    undecided = sorted(uncertain - held)
    return present, absent, undecided, sorted(held), p


def install_local(A, nollm_path, band, tetto=False, tetto_file=None, livello=0.95):
    """Ibrido: il classificatore locale fissa le etichette fuori dalla banda, il LLM decide le altre."""
    local = {}
    for line in open(nollm_path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            local[(r["task"], r["key"])] = r
    allowed = {}
    if tetto:
        from tetto import Ceiling, allowed_by_fold
        ceiling = Ceiling(tetto_file)
        for task in ("type", "scheme"):
            allowed[task], _ = allowed_by_fold(list(local.values()), task, ceiling, livello)
            print(f"[ibrido] regola del tetto ({ceiling.source}), {task}: etichette al LLM per fold {allowed[task]}",
                  file=sys.stderr)
    index = {}
    stats = {"local": 0, "llm": 0, "missing": 0, "held": 0}
    atexit.register(lambda: print(
        f"[ibrido] banda {band}{' + tetto' if tetto else ''}: {stats['local']} decisi in locale, {stats['llm']} al LLM, "
        f"{stats['held']} etichette incerte tenute in locale dal tetto, {stats['missing']} senza previsione locale "
        "(devono essere 0)", file=sys.stderr))

    original_load, original_prepare = A.load_corpus, A._prepare_item

    def load_corpus():
        df, model, embeddings, semantic = original_load()
        for row in df.to_dict(orient="records"):
            index.setdefault((row["file"], str(row["text"])), row["file"] + ":" + str(row["id"]))
        return df, model, embeddings, semantic

    async def prepare(retrieve_fn, text, task, exclude_doc_id, top_k, max_bytes, use_gate, label_gate):
        # use_gate=False: nell'ibrido decide solo il locale, non la risposta diretta per accordo dei vicini
        item = await original_prepare(retrieve_fn, text, task, exclude_doc_id, top_k, max_bytes, False, label_gate)
        rec = local.get((task, index.get((exclude_doc_id, str(text)), "")))
        if task not in ("type", "scheme") or rec is None:
            stats["missing"] += 1
            return item
        rule = allowed[task].get(int(rec["fold"]), []) if tetto else None
        present, absent, undecided, held, p = split_labels(rec, item["labels"], band, rule)
        stats["held"] += len(held)
        labels = sorted(set(rec["labels"]) & item["labels"]) or sorted(present)
        item["lgate"] = {"present": sorted(present), "absent": sorted(absent), "undecided": undecided,
                         "decided": not undecided, "fallback": labels,
                         "probabilities": {l: round(q, 4) for l, q in p.items()},
                         "reliable": sorted(p), "source": "nollm", "band": band}
        if tetto:
            item["lgate"].update({"ceiling_rule": True, "ceiling_allowed": rule, "ceiling_held": held})
        item["present"], item["absent"] = present, absent
        used = [e["example_id"] for e in item["examples"]]
        item["decided"] = ("local", labels, used) if not undecided else None
        stats["local" if not undecided else "llm"] += 1
        return item

    A.load_corpus, A._prepare_item = load_corpus, prepare


def main():
    import rag_config  # noqa: F401  carica config.env
    ap = argparse.ArgumentParser(description="Configurazione finale e sistema ibrido, con Gemini o un altro modello")
    ap.add_argument("--provider", default="gemini",
                    choices=["gemini", "openrouter", "groq", "cerebras", "mistral", "nvidia"])
    ap.add_argument("--model", default=None, help="id del modello (default per Gemini: GEMINI_MODEL di config.env)")
    ap.add_argument("comando", choices=["pipeline", "ibrido", "campione"])
    ap.add_argument("--band", type=float, default=0.3, help="ibrido: etichetta incerta se band < p < 1 - band")
    ap.add_argument("--tetto", action="store_true", help="ibrido: aggiunge la regola del tetto umano")
    ap.add_argument("--tetto-file", default=None)
    ap.add_argument("--livello", type=float, default=0.95)
    ap.add_argument("--nollm", default=str(ROOT / "results" / "nollm_predictions.jsonl"))
    ap.add_argument("--senza-contesto", action="store_true",
                    help="configurazione finale della tesi, senza contesto della sentenza (da usare sempre)")
    args, rest = ap.parse_known_args()

    if args.provider != "gemini":
        if not args.model:
            raise SystemExit("--model è obbligatorio con un provider diverso da gemini")
        from altro_llm import install
        install(args.provider, args.model)        # sostituisce il client Gemini e il nome del modello
    elif args.model:
        rest += ["--model", args.model]

    import ablation.ablation_nolabelgate as N              # base = config9 senza gate per etichetta + filtro su Class
    A = N.A
    arm = ARM_SENZA_CONTESTO if args.senza_contesto else ARM
    print(f"[finale] configurazione {'senza' if args.senza_contesto else 'con'} contesto della sentenza "
          f"(braccio {arm}), provider {args.provider}", file=sys.stderr)
    if args.comando == "campione":
        if "--output" not in rest:
            rest += ["--output", str(N.DEFAULT_OUTPUT)]
        rest += ["--tasks", "scheme"] if "--tasks" not in rest else []
    elif "--output" not in rest and "--dry-run" not in rest:
        raise SystemExit("--output è obbligatorio: usa un file nuovo per ogni modello e ogni comando")
    if args.comando == "ibrido":
        install_local(A, args.nollm, args.band, args.tetto, args.tetto_file, args.livello)
        # come nella configurazione finale il LLM decide senza prior_filter e senza recupero di Itpr
        A.ARMS[arm] = ({"batch_context": not args.senza_contesto, "prior_filter": False, "rescue": False}, "ibrido",
                       f"ibrido banda {args.band}{' + tetto' if args.tetto else ''}")
    run_args = A.parse_args(["run", "--arms", arm] + rest)
    A.load_env()
    asyncio.run(A.run_arms(run_args))


if __name__ == "__main__":
    main()
