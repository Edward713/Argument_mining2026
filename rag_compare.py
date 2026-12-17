# Funzioni comuni agli script di valutazione: caricamento del corpus, scelta dei passaggi di test, metriche, lettura dei JSONL
import json
import os
import random
from collections import Counter
from pathlib import Path
from rag_mod.rag_few_shot import TASK_COLUMNS


BASE_DIR = Path(__file__).resolve().parent
SEED = 13
MAX_EXAMPLES = 5
MIN_EXAMPLES = 3
CONTEXT_BYTES = 12000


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


# F1 pesato: media degli F1 per etichetta pesata per il supporto gold (numero di casi gold
# dell'etichetta). Le etichette solo predette (supporto 0) non contano.
def weighted_f1(golds, predictions):
    scores = f1_per_label(golds, predictions)
    support = Counter(label for gold in golds for label in gold)
    total = sum(support.values())
    return sum(scores[label] * n for label, n in support.items()) / total if total else 0.0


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


# Sceglie i passaggi di test da valutare nei fold indicati
def select_targets(df, task, folds, limit, seed):
    rows = [row for row in df.to_dict(orient="records")
            if row["split"] in folds and row["element"] in ("prem", "conc")
            and str(row["text"]).strip() and gold_labels(row, task)]
    rows.sort(key=lambda row: (row["file"], str(row["id"])))
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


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


# Riduce gli esempi recuperati ai soli metadati utili per la traccia decisionale
def compact_retrieved(examples):
    return [{"id": e["example_id"], "output": e["output"], "score": e.get("score")}
            for e in (examples or [])]


# Verifica se le etichette gold compaiono negli esempi recuperati: esatto, sparso, parziale, assente
def gold_coverage(gold, retrieved, task):
    gold_set = set(gold or [])
    if not retrieved or not gold_set:
        return "assente"
    ex_sets = [{e["output"]} if task == "element" else set(e["output"]) for e in retrieved]
    if any(es == gold_set for es in ex_sets):
        return "esatto"
    union = set().union(*ex_sets)
    if gold_set <= union:
        return "sparso"
    if gold_set & union:
        return "parziale"
    return "assente"

def _enrich_errors(wrong_records):
    if not wrong_records:
        return {}
    from pre_agent import load_dataset_from_folder
    folder = os.getenv("DEMOSTHENES_DATASET_DIR", str(BASE_DIR / "demosthenes_updated_json"))
    df = load_dataset_from_folder(folder)
    return {row["file"] + ":" + str(row["id"]): row["text"]
            for row in df.to_dict(orient="records")}


# Formatta i passaggi decisionali (esempi, gate, spiegazione LLM) di un singolo errore
def _format_error_trace(rec, text=""):
    used = set(rec.get("used_example_ids") or [])
    cov = rec.get("gold_in_examples") or gold_coverage(rec["gold"], rec.get("retrieved"), rec["task"])
    lines = [
        f"[{rec['task']} | {rec['arm']} | {rec['key']} | fold {rec.get('fold', '?')}]",
        f"  Gold: {rec['gold']}  ->  Predetto: {rec['labels']}  |  Deciso da: {rec.get('decided_by', '?')}  |  Gold negli esempi: {cov}",
    ]
    if text:
        snippet = " ".join(str(text).split())
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        lines.append(f'  Testo: "{snippet}"')
    retrieved = rec.get("retrieved") or []
    lines.append(f"  1. Esempi recuperati ({len(retrieved)}):")
    for idx, ex in enumerate(retrieved, start=1):
        tag = " [citato da LLM]" if ex["id"] in used else ""
        score = f" score={ex['score']:.4f}" if ex.get("score") is not None else ""
        lines.append(f"     - [{idx}] {ex['id']}  output={ex['output']}{score}{tag}")
    gate = rec.get("gate")
    if isinstance(gate, dict):
        if gate.get("decided"):
            lines.append(
                f"  2. Gate: DECISO -> {gate.get('labels')} "
                f"(prec_train={gate.get('training_precision')}, lb={gate.get('precision_lower_bound')}, "
                f"soglia={gate.get('required_precision')})")
        else:
            lines.append(f"  2. Gate: non deciso ({gate.get('reason', '-')})")
    if rec.get("explanation"):
        lines.append(f"  3. Spiegazione/cue LLM: {rec['explanation']}")
    lgate = rec.get("label_gate")
    if isinstance(lgate, dict):
        lines.append(f"  3b. Gate per etichetta: presenti={lgate.get('present')} "
                     f"assenti={lgate.get('absent')} incerte={lgate.get('undecided')} "
                     f"p={lgate.get('probabilities')}")
    return "\n".join(lines)
