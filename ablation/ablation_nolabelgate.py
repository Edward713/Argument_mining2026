# Ablation study della nuova soluzione: config9 SENZA gate per etichetta, con gli indizi testuali e con il filtro
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np

# La cartella principale del progetto va nel percorso dei moduli: così lo script funziona sia come
# "python ablation/<script>.py" sia come "python -m ablation.<script>" dalla cartella principale.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ablation.ablation_config9 as A

DEFAULT_OUTPUT = A.BASE_DIR / "results" / "ablation_nolabelgate.jsonl"
SOURCE_ARM = "no_label_gate+class_cue_filter"   # nome della stessa configurazione in ablation_config9.py
LABELS = {"type": ["F", "L"], "scheme": ["Aut", "Class", "Itpr", "Prec", "Princ", "Rule"]}   # Tele escluso

# Base = config9 senza gate per etichetta e con filtro su Class. Senza gate per etichetta non ci sono gate_p, né
# etichette bloccate, e prior_filter e rescue non hanno probabilità su cui lavorare: non sono bracci di questa ablazione.
A.FULL = dict(A.FULL, label_gate=False, class_cue_filter=True, batch_context=False)

# Contesto della sentenza (soluzione 1): i passaggi di un batch sono già passaggi della stessa sentenza in ordine di
# lettura; con batch_context l'istruzione chiede di usarli come contesto invece di classificarli "independently".
# Non aggiunge campi al prompt: cambia solo l'istruzione (pochi token in più per chiamata).
CONTEXT_EN = ("Classify EACH element of targets. Targets are passages of the same judgment in reading order: when "
              "they are consecutive, use the adjacent targets as context (for example, enumerated conditions such as "
              "'First...', 'Second...', 'Third...' usually share the same scheme), but assign each target only the "
              "labels supported by its own text")
_instruction = A.instruction


def _instruction_with_context(task, f, gated):
    text = _instruction(task, f, gated)
    if f.get("batch_context") and f["lang"] == "en":
        head = "Classify EACH element of targets independently"
        assert text.startswith(head), "istruzione di config9 cambiata: aggiornare batch_context"
        text = CONTEXT_EN + text[len(head):]
    return text


A.instruction = _instruction_with_context

# Testi degli esempi (come config11, modalità _demos di rag_ranking_compare.py): oltre ai voti dei vicini, ogni
# target riceve gli example_ids dei suoi vicini e il payload contiene il pool condiviso e deduplicato dei passaggi
# annotati (input + output). Stessa costruzione e stessa frase dell'istruzione di classify_batch_with_rag.
DEMOS_EN = ", plus examples (the annotated passages referenced by each target's example_ids)"
DEMOS_IT = ", più examples (i passaggi annotati richiamati dagli example_ids di ogni target)"
_build_request = A.build_request


def _build_request_with_demos(items, task, f):
    contents, sys_instruction, schema = _build_request(items, task, f)
    if not f.get("demos"):
        return contents, sys_instruction, schema
    payload = json.loads(contents)
    pool, seen = [], set()
    for target, item in zip(payload["targets"], items):
        if not item["examples"]:
            continue
        text = target.pop("target_text")
        target["example_ids"] = [e["example_id"] for e in item["examples"]]
        target["target_text"] = text
        for e in item["examples"]:
            if e["example_id"] not in seen:
                seen.add(e["example_id"])
                pool.append({"example_id": e["example_id"], "input": e["input"], "output": e["output"]})
    if pool:
        targets = payload.pop("targets")
        payload["examples"] = pool
        payload["targets"] = targets
        hint, demos = (", to be used as hints", DEMOS_EN) if f["lang"] == "en" else (", da usare come indizi", DEMOS_IT)
        assert hint in sys_instruction, "istruzione della base cambiata: aggiornare demos"
        sys_instruction = sys_instruction.replace(hint, hint + demos, 1)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")), sys_instruction, schema


A.build_request = _build_request_with_demos
A.ARMS = {
    "base": ({}, "riferimento", "senza gate per etichetta, con indizi e filtro su Class"),
    "no_gate": ({"gate": False}, "gate",
                "niente risposta diretta per accordo dei vicini: anche quei passaggi vanno al LLM"),
    "no_cues": ({"cues": False}, "prompt", "niente detected_cues"),
    "no_neighbour_labels": ({"neighbour_labels": False}, "prompt", "niente voti dei vicini"),
    "no_codebook": ({"codebook": False}, "prompt", "niente definizioni delle etichette"),
    "no_reasoning_cue": ({"reasoning_cue": False}, "prompt",
                         "il modello non scrive il campo cue prima delle etichette"),
    "no_retrieval_markers": ({"retrieval_markers": False}, "retrieval",
                             "niente bonus dei marcatori nel ranking dei vicini"),
    "demos": ({"demos": True}, "prompt",
              "aggiunta (config11): anche i testi degli esempi recuperati, pool condiviso nel batch"),
    "batch_context": ({"batch_context": True}, "prompt",
                      "aggiunta: l'istruzione chiede di usare i passaggi vicini del batch come contesto"),
    "no_class_filter": ({"class_cue_filter": False}, "post-processing",
                        "uscita del LLM senza filtro su Class (0 API: ricalcolato dalla base)"),
    # Bracci aggiunti per sostituire i vecchi confronti su 30 e 100 passaggi con lo stesso campione da 150
    "solo_bm25": ({"dense": False}, "retrieval", "solo ricerca lessicale BM25 (niente Legal-BERT)"),
    "solo_legalbert": ({"bm25": False}, "retrieval", "solo ricerca semantica Legal-BERT (niente BM25)"),
    "esempi_fissi": ({"adaptive": False}, "retrieval", "sempre 5 vicini invece della selezione adattiva 3-5"),
    "partenza": ({"demos": True, "codebook": False, "cues": False, "reasoning_cue": False,
                  "neighbour_labels": False, "class_cue_filter": False, "batch_size": 1}, "riferimento",
                 "prima versione: retrieval ibrido con marcatori e testi degli esempi, un passaggio per chiamata, "
                 "senza codebook, indizi, micro-ragionamento, voti dei vicini e filtro su Class"),
}


def read(path):
    return A.read_records(Path(path))


def text_index():
    from pre_agent import load_dataset_from_folder
    folder = os.getenv("DEMOSTHENES_DATASET_DIR", str(A.BASE_DIR / "demosthenes_updated_json"))
    return {r["file"] + ":" + str(r["id"]): r["text"]
            for r in load_dataset_from_folder(folder).to_dict(orient="records")}


def cmd_import_base(args):
    """Copia come 'base' i record di una configurazione già eseguita con gli stessi flag (0 API)."""
    existing = {(r["arm"], r["task"], r["key"]) for r in read(args.output)}
    sig = A.signature(A.arm_flags("base"))
    n = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as h:
        for r in read(args.input):
            if r.get("arm") != args.source_arm or r.get("status") != "ok" or ("base", r["task"], r["key"]) in existing:
                continue
            new = dict(r, arm="base", flags=sig, derived_from=f"{args.input.name}:{args.source_arm}")
            h.write(json.dumps(new, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} record copiati come base da {args.input} ({args.source_arm})", file=sys.stderr)


def cmd_derive(args):
    """Bracci che cambiano solo il post-processing, ricalcolati dalle risposte LLM salvate della base (0 API)."""
    base = [r for r in read(args.output) if r.get("arm") == "base" and r.get("status") == "ok"]
    if not base:
        raise SystemExit("Nessun record della base: esegui prima run --arms base oppure import-base.")
    texts = text_index()
    existing = {(r["arm"], r["task"], r["key"]) for r in read(args.output)}
    arms = [a for a in A.ARMS if a != "base" and A.is_offline(a)]
    with args.output.open("a", encoding="utf-8") as h:
        for arm in arms:
            f = A.arm_flags(arm)
            n = changed = 0
            for r in base:
                if (arm, r["task"], r["key"]) in existing:
                    continue
                new = dict(r, arm=arm, flags=A.signature(f), derived_from="base")
                llm = r.get("llm_labels")
                if r.get("decided_by") == "llm" and llm is not None:
                    labels, info = A.postprocess(r["task"], llm, r.get("label_gate"), texts.get(r["key"], ""),
                                                 set(LABELS[r["task"]]) | set(llm), f)
                    changed += sorted(labels) != sorted(r["labels"])
                    new.update(labels=labels, prior_filter=info)
                h.write(json.dumps(new, ensure_ascii=False) + "\n")
                n += 1
            print(f"{arm}: {n} record scritti, {changed} con etichette diverse dalla base", file=sys.stderr)


def _scores(G, P, labels):
    def f1(j):
        tp = (G[:, j] & P[:, j]).sum(); fp = (~G[:, j] & P[:, j]).sum(); fn = (G[:, j] & ~P[:, j]).sum()
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    per = np.array([f1(j) for j in range(len(labels))])
    main = [j for j, l in enumerate(labels) if l != "Princ"]
    return np.nanmean(per), np.nanmean(per[main]), (G == P).all(1).mean()


def cmd_report(args):
    records = read(args.output)
    latest = {}
    for r in records:
        if r.get("status") == "ok":
            latest[(r["arm"], r["task"], r["key"])] = r
    arms = [a for a in A.ARMS if any(k[0] == a for k in latest)]
    rng = np.random.default_rng(13)
    for task in args.tasks:
        labels = LABELS[task]
        base = {k[2]: r for k, r in latest.items() if k[0] == "base" and k[1] == task}
        if not base:
            print(f"\n{task}: nessun record della base"); continue
        print(f"\n{task} (Tele escluso; Δ e IC95 per sentenza rispetto alla base sugli stessi passaggi)")
        head = (f"  {'braccio':22s} {'n':>4s}  {'macroF1':>7s} {'Δ':>7s} {'IC95':>17s}   {'senza Princ':>11s} {'Δ':>7s} "
                f"{'IC95':>17s}   {'exact':>5s} {'Δ':>7s}  {'senza LLM':>9s} {'token/pass':>10s} {'chiamate':>8s}")
        print(head)
        for arm in arms:
            recs = {k[2]: r for k, r in latest.items() if k[0] == arm and k[1] == task}
            keys = sorted(set(recs) & set(base))
            if not keys:
                continue
            G = np.array([[l in base[k]["gold"] for l in labels] for k in keys])
            P = np.array([[l in recs[k]["labels"] for l in labels] for k in keys])
            B = np.array([[l in base[k]["labels"] for l in labels] for k in keys])
            doc = np.array([k.split(":")[0] for k in keys])
            s, sb = _scores(G, P, labels), _scores(G, B, labels)
            docs = np.unique(doc); idx = {d: np.flatnonzero(doc == d) for d in docs}
            diffs = []
            if arm != "base":
                for _ in range(args.reps):
                    ix = np.concatenate([idx[d] for d in rng.choice(docs, len(docs))])
                    diffs.append(np.subtract(_scores(G[ix], P[ix], labels), _scores(G[ix], B[ix], labels)))
            diffs = np.array(diffs)
            def cell(i):
                if arm == "base":
                    return f"{'-':>7s} {'-':>17s}"
                lo, hi = np.nanpercentile(diffs[:, i], [2.5, 97.5])
                star = "*" if lo > 0 or hi < 0 else " "
                return f"{s[i] - sb[i]:+7.3f} [{lo:+.3f}, {hi:+.3f}]{star}"
            no_llm = np.mean([recs[k].get("decided_by") != "llm" for k in keys])
            tok = np.mean([recs[k].get("total_tokens") or 0 for k in keys])
            calls = sum(recs[k].get("model_calls") or 0 for k in keys)
            princ = f"{s[1]:11.3f} {cell(1)}" if "Princ" in labels else f"{'-':>11s} {'-':>7s} {'-':>17s} "
            dex = "-" if arm == "base" else f"{s[2] - sb[2]:+.3f}"
            print(f"  {arm:22s} {len(keys):4d}  {s[0]:7.3f} {cell(0)}   {princ}   {s[2]:5.3f} {dex:>7s}  "
                  f"{no_llm:9.1%} {tok:10.0f} {calls:8.0f}")
    print("\n* = IC95 che non contiene 0. Tele escluso da tutte le macro-F1.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Ablation study della soluzione senza gate per etichetta")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    imp = sub.add_parser("import-base", help="Copia come base una configurazione già eseguita (0 API)")
    imp.add_argument("--input", type=Path, required=True)
    imp.add_argument("--source-arm", default=SOURCE_ARM)
    imp.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    der = sub.add_parser("derive", help="Bracci di post-processing dalle risposte della base (0 API)")
    der.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    rep = sub.add_parser("report")
    rep.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    rep.add_argument("--tasks", nargs="+", choices=["type", "scheme"], default=["scheme", "type"])
    rep.add_argument("--reps", type=int, default=2000)
    args, rest = p.parse_known_args(argv)
    if args.command == "list":
        for name, (_, group, desc) in A.ARMS.items():
            mode = "offline (0 API)" if name != "base" and A.is_offline(name) else "Gemini"
            print(f"{name:22s} {group:16s} {mode:16s} {desc}")
    elif args.command == "import-base":
        cmd_import_base(args)
    elif args.command == "derive":
        cmd_derive(args)
    elif args.command == "report":
        cmd_report(args)
    return rest


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        # stesso comando run di ablation_config9.py, con la nuova base e il file di output di default nuovo
        if "--output" not in sys.argv:
            sys.argv += ["--output", str(DEFAULT_OUTPUT)]
        args = A.parse_args(sys.argv[1:])
        A.load_env()
        asyncio.run(A.run_arms(args))
    else:
        main()
