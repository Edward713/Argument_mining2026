# Confronta i metodi RAG (base, try1, try2, mod1) con prove offline(proxy) o chiamando Gemini(llm)
import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from rag_mod.rag_classifier import classify_with_rag, local_retrieve, render_demonstrations
from rag_config import load_env
from rag_mod.rag_few_shot import TASK_COLUMNS, json_bytes
from rag_mod.rag_smart import make_retriever


BASE_DIR = Path(__file__).resolve().parent
SEED = 13
MAX_EXAMPLES = 5
MIN_EXAMPLES = 3
CONTEXT_BYTES = 12000
ARMS = {
    "base": {"strategy": "hybrid", "compact": False, "gate": False, "markers": False},
    "try1": {"strategy": "adaptive", "compact": True, "gate": False, "markers": False},
    "try2": {"strategy": "adaptive", "compact": True, "gate": False, "markers": True},
    "mod1": {"strategy": "cascade", "compact": True, "gate": True, "markers": True},
}


# Estrae le etichette reali di un passaggio per il compito scelto
def gold_labels(row, task):
    value = row[TASK_COLUMNS[task]]
    return sorted({value} if task == "element" else set(value)) if value else []


# Calcola l'F1 per ogni singola etichetta
def f1_per_label(golds, predictions):
    scores = {}
    for label in sorted(set().union(*golds, *predictions)):
        tp = sum(label in g and label in p for g, p in zip(golds, predictions))
        fp = sum(label not in g and label in p for g, p in zip(golds, predictions))
        fn = sum(label in g and label not in p for g, p in zip(golds, predictions))
        scores[label] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return scores


# Calcola la media dell'F1 tra tutte le etichette
def macro_f1(golds, predictions):
    scores = f1_per_label(golds, predictions)
    return sum(scores.values()) / len(scores) if scores else 0.0


# Simula la risposta scegliendo l'etichetta più votata tra gli esempi trovati
def vote(outputs, task):
    counts = Counter(label for output in outputs for label in output)
    if not counts:
        return set()
    best = min(counts, key=lambda label: (-counts[label], label))
    if task == "element":
        return {best}
    return {label for label, n in counts.items() if 2 * n >= len(outputs)} or {best}


# Formatta una tabella di testo ben allineata
def table(headers, rows):
    rows = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()
    return "\n".join([line(headers), line(["-" * w for w in widths])] + [line(r) for r in rows])


# Carica tutto il dataset e gli embedding una sola volta
def load_corpus():
    from pre_agent import prepare_agent_data
    folder = os.getenv("DEMOSTHENES_DATASET_DIR", str(BASE_DIR / "demosthenes_updated_json"))
    df, model, _docs, embeddings, semantic = prepare_agent_data(folder)
    return df, model, embeddings, semantic


# Sceglie i passaggi di test da valutare nei fold indicati (opzionalmente bilanciati per classe)
def select_targets(df, task, folds, limit, seed, balanced):
    rows = [row for row in df.to_dict(orient="records")
            if row["split"] in folds and row["element"] in ("prem", "conc")
            and str(row["text"]).strip() and gold_labels(row, task)]
    rows.sort(key=lambda row: (row["file"], str(row["id"])))
    random.Random(seed).shuffle(rows)
    if limit and balanced:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(gold_labels(row, task))].append(row)
        queues = sorted(groups.values(), key=len)
        rows = []
        while any(queues) and len(rows) < limit:
            for queue in queues:
                if queue and len(rows) < limit:
                    rows.append(queue.pop(0))
    return rows[:limit] if limit else rows


# Tiene in memoria i retriever già pronti per non ricaricarli ogni volta
class Retrievers:
    def __init__(self, df, model, embeddings, semantic, args):
        self.df, self.model, self.embeddings, self.semantic = df, model, embeddings, semantic
        self.args = args
        self.query_cache = {}
        self.cache = {}

    # Restituisce (o crea al momento) il retriever per un fold e un braccio
    def get(self, fold, arm):
        strategy, markers = ARMS[arm]["strategy"], ARMS[arm]["markers"]
        key = (fold, strategy, markers)
        if key not in self.cache:
            self.cache[key] = make_retriever(
                self.df, self.model, self.embeddings, self.semantic, holdout_fold=fold,
                max_examples=MAX_EXAMPLES, max_context_bytes=CONTEXT_BYTES,
                strategy=strategy, min_examples=MIN_EXAMPLES,
                pool_size=self.args.candidates, gate_precision=self.args.gate_precision,
                marker_bias=self.args.marker_bias if markers else 0.0,
                query_cache=self.query_cache)
        return self.cache[key]


# Prova tutti i bracci solo in locale senza chiamare Gemini
def run_proxy(args):
    df, model, embeddings, semantic = load_corpus()
    retrievers = Retrievers(df, model, embeddings, semantic, args)
    arms = list(args.arms or ARMS)
    rows_out = []
    for task in args.tasks:
        targets = select_targets(df, task, args.folds, args.limit, SEED, False)
        for arm in arms:
            if ARMS[arm]["gate"]:
                for fold in sorted({int(row["split"]) for row in targets}):
                    retrievers.get(fold, arm).gate_reliability(task)
            golds, votes, sizes, sent, millis, covered, same = [], [], [], [], [], [], []
            stopped = gated = gated_right = 0
            backend = ""
            for row in targets:
                retriever = retrievers.get(int(row["split"]), arm)
                started = time.perf_counter()
                result = retriever.retrieve(row["text"], task, row["text"], row["file"],
                                            MAX_EXAMPLES, CONTEXT_BYTES)
                millis.append((time.perf_counter() - started) * 1000)
                backend = result["backend"]
                outputs = [{e["output"]} if task == "element" else set(e["output"])
                           for e in result["examples"]]
                gold = set(gold_labels(row, task))
                golds.append(gold)
                votes.append(vote(outputs, task))
                covered.append(len(gold & set().union(*outputs)) / len(gold) if outputs else 0.0)
                same.append(any(output == gold for output in outputs))
                stopped += bool(result.get("adaptive", {}).get("agreement"))
                gate = result.get("gate") or {}
                if ARMS[arm]["gate"] and gate.get("decided"):
                    gated += 1
                    gated_right += set(gate["labels"]) == gold
                    sizes.append(0)
                    sent.append(0)
                else:
                    sizes.append(len(outputs))
                    sent.append(json_bytes(render_demonstrations(
                        result["examples"], ARMS[arm]["compact"])[0]))
            if not targets:
                continue
            adaptive = ARMS[arm]["strategy"] != "hybrid"
            rows_out.append([
                task, arm, backend, len(targets), f"{macro_f1(golds, votes):.3f}",
                f"{np.mean(covered):.3f}", f"{np.mean(same):.3f}",
                f"{100 * stopped / len(targets):.0f}%" if adaptive else "-",
                f"{100 * gated / len(targets):.1f}%" if ARMS[arm]["gate"] else "-",
                f"{gated_right / gated:.3f}" if gated else "-",
                f"{np.mean(sizes):.2f}", f"{np.mean(sent):.0f}", f"{np.mean(millis):.1f}",
                f"{np.percentile(millis, 95):.1f}"])
    print(table(["task", "braccio", "backend", "n", "macroF1 voto", "copertura gold",
                 "insieme gold", "vicini concordi", "senza LLM", "esatte gate", "esempi", "byte demo",
                 "ms medi", "ms p95"], rows_out))


# Legge i risultati già salvati da un file JSONL saltando eventuali righe interrotte
def read_records(path):
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


# Esegue tutte le classificazioni con Gemini in parallelo gestendo pause, retry e salvataggio
async def classify_all(args, client, model_name, retrievers, jobs, done):
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    gate = asyncio.Lock()
    last_start = 0.0

    # Aspetta l'intervallo minimo prima di avviare la richiesta successiva
    async def pace():
        nonlocal last_start
        if args.min_interval <= 0:
            return
        async with gate:
            wait = last_start + args.min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            last_start = time.monotonic()

    # Classifica un singolo passaggio (con eventuali retry) e salva la riga nel file JSONL
    async def one(arm, task, row, signature):
        nonlocal finished
        key = row["file"] + ":" + str(row["id"])
        record = {"arm": arm, "task": task, "key": key, "fold": int(row["split"]),
                  "gold": gold_labels(row, task), "model": model_name, "config": signature}
        async with semaphore:
            for attempt in range(args.retries + 1):
                await pace()
                started = time.perf_counter()
                try:
                    result = await classify_with_rag(
                        client, local_retrieve(retrievers.get(int(row["split"]), arm)),
                        model_name, row["text"], task=task,
                        exclude_doc_id=row["file"], max_searches=1,
                        top_k=MAX_EXAMPLES, max_context_bytes=CONTEXT_BYTES,
                        compact=ARMS[arm]["compact"], use_gate=ARMS[arm]["gate"])
                    usage = result["metrics"]["token_usage"] or {}
                    if result["decided_by"] == "gate":
                        usage = {"prompt_token_count": 0, "candidates_token_count": 0,
                                 "total_token_count": 0}
                    record.update({
                        "status": result["status"], "labels": result["labels"],
                        "decided_by": result["decided_by"],
                        "examples": (0 if result["decided_by"] == "gate"
                                     else result["metrics"]["examples_count"]),
                        "retrieval_calls": result["metrics"]["retrieval_calls"],
                        "model_calls": result["metrics"]["model_calls"],
                        "prompt_tokens": usage.get("prompt_token_count"),
                        "output_tokens": usage.get("candidates_token_count"),
                        "total_tokens": usage.get("total_token_count"),
                        "backend": (result["retrievals"] or [{}])[0].get("backend"),
                        "error": None})
                    break
                except Exception as exc:
                    record.update({"status": "error", "labels": [],
                                   "error": f"{type(exc).__name__}: {exc}"[:300]})
                    if isinstance(exc, ValueError) or attempt == args.retries:
                        break
                    await asyncio.sleep(args.retry_wait * 2 ** attempt)
            record["elapsed_s"] = round(time.perf_counter() - started, 3)
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        finished += 1
        if finished % 20 == 0 or finished == len(pending):
            print(f"[{finished}/{len(pending)}]", file=sys.stderr, flush=True)

    pending = [job for job in jobs if (job[0], job[1], job[2]["file"] + ":" + str(job[2]["id"]),
                                       job[3]) not in done]
    await asyncio.gather(*(one(*job) for job in pending))


# Prepara i test mancanti, li manda a Gemini e stampa la tabella finale
def run_llm(args):
    from google import genai
    from rag_config import GEMINI_API_KEY, MODEL_NAME
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY non trovata. Impostala in config.env o nell'ambiente.")
    df, model, embeddings, semantic = load_corpus()
    retrievers = Retrievers(df, model, embeddings, semantic, args)
    arms = list(args.arms or ["base", "mod1"])
    jobs = []
    for task in args.tasks:
        targets = select_targets(df, task, args.folds, args.limit, SEED, False)
        for arm in arms:
            signature = json.dumps({**ARMS[arm], "k": MAX_EXAMPLES,
                "k_min": MIN_EXAMPLES, "candidates": args.candidates,
                "bytes": CONTEXT_BYTES, "semantic": bool(semantic),
                "gate_precision": args.gate_precision if ARMS[arm]["gate"] else None,
                "marker_bias": args.marker_bias if ARMS[arm]["markers"] else 0.0},
                sort_keys=True)
            jobs += [(arm, task, row, signature) for row in targets]
    done = {(r["arm"], r["task"], r["key"], r.get("config")) for r in read_records(args.output)
            if r.get("status") != "error" and r.get("model") == MODEL_NAME}
    client = genai.Client(api_key=GEMINI_API_KEY)
    asyncio.run(classify_all(args, client, MODEL_NAME, retrievers, jobs, done))
    print(report(read_records(args.output)))


# Legge il file JSONL e stampa la tabella di confronto sui passaggi comuni a tutti i bracci
def report(records):
    latest = {}
    for record in records:
        latest[(record["arm"], record["task"], record["key"])] = record
    by_task = defaultdict(lambda: defaultdict(dict))
    for (arm, task, key), record in latest.items():
        by_task[task][arm][key] = record
    mean = lambda values: (f"{np.mean(values):.0f}" if values else "-")
    rows = []
    for task in sorted(by_task):
        arms = by_task[task]
        common = set.intersection(*(set(v) for v in arms.values()))
        for arm in [a for a in ARMS if a in arms]:
            items = [arms[arm][key] for key in sorted(common)]
            if not items:
                continue
            golds = [set(r["gold"]) for r in items]
            predictions = [set(r["labels"]) for r in items]
            valid = [r for r in items if r["status"] != "error"]
            latency = [r["elapsed_s"] for r in valid]
            rows.append([
                task, arm, len(items), f"{macro_f1(golds, predictions):.3f}",
                f"{np.mean([g == p for g, p in zip(golds, predictions)]):.3f}",
                f"{100 * np.mean([r['status'] == 'insufficient_context' for r in items]):.1f}%",
                f"{100 * np.mean([r['status'] == 'error' for r in items]):.1f}%",
                f"{100 * np.mean([r.get('decided_by') == 'gate' for r in items]):.1f}%",
                mean([r["prompt_tokens"] for r in valid if r.get("prompt_tokens") is not None]),
                mean([r["output_tokens"] for r in valid if r.get("output_tokens") is not None]),
                mean([r["total_tokens"] for r in valid if r.get("total_tokens") is not None]),
                f"{np.mean([r['model_calls'] for r in valid]):.2f}" if valid else "-",
                f"{np.mean([r['examples'] for r in valid]):.2f}" if valid else "-",
                f"{np.mean(latency):.2f}" if valid else "-",
                f"{np.percentile(latency, 95):.2f}" if valid else "-"])
    if not rows:
        return "Nessun risultato confrontabile."
    return table(["task", "braccio", "n", "macroF1", "esatte", "astenute", "errori",
                  "senza LLM", "token in", "token out", "token tot", "chiamate", "esempi",
                  "s medi", "s p95"], rows)


# Legge il comando (proxy, llm, report) e le opzioni da terminale
#aggiunge tutte le indicazioni per gestire i parametri di esecuzione
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Confronto strategie RAG (base, try1, try2, mod1)")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p, limit):
        p.add_argument("--arms", nargs="+", choices=list(ARMS))
        p.add_argument("--tasks", nargs="+", choices=list(TASK_COLUMNS),
                       default=list(TASK_COLUMNS))
        p.add_argument("--folds", nargs="+", type=int, choices=range(1, 6),
                       default=list(range(1, 6)))
        p.add_argument("--limit", type=int, default=limit)
        p.add_argument("--candidates", type=int, default=10)
        p.add_argument("--gate-precision", type=float, default=0.9)
        p.add_argument("--marker-bias", type=float, default=0.7)

    common(commands.add_parser("proxy", help="Confronto senza LLM"), 0)
    llm = commands.add_parser("llm", help="Confronto con Gemini")
    common(llm, 50)
    llm.add_argument("--output", type=Path, default=BASE_DIR / "results" / "rag_compare.jsonl")
    llm.add_argument("--concurrency", type=int, default=4)
    llm.add_argument("--retries", type=int, default=2)
    llm.add_argument("--retry-wait", type=float, default=1.0)
    llm.add_argument("--min-interval", type=float, default=0.0)
    rep = commands.add_parser("report", help="Riepilogo file JSONL")
    rep.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "llm" and (args.retry_wait < 0 or args.min_interval < 0):
        parser.error("--retry-wait e --min-interval non possono essere negativi")
    if args.command != "report":
        args.folds = set(args.folds)
    return args


# Punto di ingresso: esegue la modalità scelta da terminale
def main(argv=None):
    args = parse_args(argv)
    load_env()
    if args.command == "proxy":
        run_proxy(args)
    elif args.command == "llm":
        run_llm(args)
    else:
        print(report(read_records(args.file)))


if __name__ == "__main__":
    main()
