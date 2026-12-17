"""Confidence-guided cascade: local no-LLM classifier first, LLM only on the labels it is unsure about.

Rule: a label is "uncertain" when the local probability p is in (band, 1 - band). A passage goes to the
LLM only if it has at least one uncertain label, and the LLM decides only those labels; every other label
keeps the local decision. With no uncertain label the passage costs 0 tokens.

The cascade is simulated offline from saved runs: the local predictions (`rag_nollm.py` output) and a
full-corpus LLM run (results/config9_finale_gemini35.jsonl for scheme, results/finale_gemini_type.jsonl for type). Tokens of a passage sent to the LLM are those the
LLM pipeline spent on it in that run (type passages the run closed with its own gate get the mean cost of
the called ones). Smaller batches cost a bit more per passage, so the figures are estimates to be
confirmed by a real run.

Commands
  complementarita  local vs LLM on the same passages: who is right where, and the oracle ceiling
  calibrazione     local error rate by confidence (per passage and per label): is p trustworthy?
  curva            cost-quality curve of the cascade over the band; band chosen on the training folds
                   (leave-one-fold-out: cheapest band within --tol of the best); 95% CI by resampling judgments; writes a CSV for the thesis plots

Examples
  python router_study/cascata.py complementarita --llm results/config9_finale_gemini35.jsonl --tasks scheme
  python router_study/cascata.py complementarita --llm results/finale_gemini_type.jsonl --tasks type
  python router_study/cascata.py calibrazione
  python router_study/cascata.py curva --llm results/config9_finale_gemini35.jsonl --tasks scheme --csv router_study/curva_scheme.csv

Only numpy is needed.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"type": ["F", "L"], "scheme": ["Aut", "Class", "Itpr", "Prec", "Princ", "Rule"]}
BANDS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]  # 0.0 = every label uncertain = always LLM


# ---------------------------------------------------------------- data
def load(path):
    """Last record with status ok for each (task, key)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("status", "ok") == "ok":
                out[(r["task"], r["key"])] = r
    return out


class Task:
    """Aligned local predictions and LLM run for one task."""

    def __init__(self, task, local, llm):
        self.task, self.labels = task, LABELS[task]
        self.keys = sorted(k for k in local if k[0] == task and (llm is None or k in llm))
        self.gold = [set(local[k]["gold"]) for k in self.keys]
        self.local = [set(local[k]["labels"]) for k in self.keys]
        self.p = np.array([[local[k]["probabilities"].get(l, 0.0) for l in self.labels] for k in self.keys])
        self.fold = np.array([local[k]["fold"] for k in self.keys])
        self.doc = np.array([k[1].split(":")[0] for k in self.keys])
        if llm is not None:
            self.llm = [set(llm[k]["labels"]) for k in self.keys]
            called = np.array([llm[k]["decided_by"] == "llm" for k in self.keys])
            tok = np.array([llm[k]["total_tokens"] or 0 for k in self.keys], float)
            tok[~called] = tok[called].mean() if called.any() else 0.0
            self.tok = tok

    def confidence(self):
        """Passage confidence: product over labels of max(p, 1-p). (The `confidence` field of the local
        output is only computed for type; for scheme it is always 1.)"""
        return np.prod(np.maximum(self.p, 1 - self.p), axis=1)


# ---------------------------------------------------------------- metrics
def scores(gold, pred, labels):
    """(macro-F1, macro-F1 without Princ, exact match)."""
    def macro(labs):
        f1 = []
        for lab in labs:
            tp = sum(lab in g and lab in p for g, p in zip(gold, pred))
            fp = sum(lab not in g and lab in p for g, p in zip(gold, pred))
            fn = sum(lab in g and lab not in p for g, p in zip(gold, pred))
            if tp + fp + fn:
                f1.append(2 * tp / (2 * tp + fp + fn))
        return float(np.mean(f1))
    return macro(labels), macro([l for l in labels if l != "Princ"]), float(np.mean([g == p for g, p in zip(gold, pred)]))


def per_label_f1(gold, pred, labels):
    out = {}
    for lab in labels:
        tp = sum(lab in g and lab in p for g, p in zip(gold, pred))
        fp = sum(lab not in g and lab in p for g, p in zip(gold, pred))
        fn = sum(lab in g and lab not in p for g, p in zip(gold, pred))
        out[lab] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return out


def bootstrap_diff(T, base, new, n=1000, seed=0):
    """95% CI of (new - base) for the three scores, resampling whole judgments."""
    rng = np.random.default_rng(seed)
    docs = np.unique(T.doc)
    idx = {d: np.flatnonzero(T.doc == d) for d in docs}
    diffs = []
    for _ in range(n):
        s = np.concatenate([idx[d] for d in rng.choice(docs, len(docs))])
        g = [T.gold[i] for i in s]
        a = scores(g, [base[i] for i in s], T.labels)
        b = scores(g, [new[i] for i in s], T.labels)
        diffs.append(np.subtract(b, a))
    diffs = np.array(diffs)
    return np.percentile(diffs, 2.5, axis=0), np.percentile(diffs, 97.5, axis=0)


# ---------------------------------------------------------------- cascade
def cascade(T, band):
    """Predictions, passages sent to the LLM (bool array) and mean tokens per passage for a band."""
    uncertain = (T.p > band) & (T.p < 1 - band) if band > 0 else np.ones_like(T.p, bool)
    sent = uncertain.any(axis=1)
    pred = []
    for i in range(len(T.keys)):
        s = set(T.local[i])
        for j, lab in enumerate(T.labels):
            if uncertain[i, j]:
                s = s | {lab} if lab in T.llm[i] else s - {lab}
        pred.append(s)
    return pred, sent, T.tok[sent].sum() / len(T.keys)


def cascade_cv(T, tol=0.01, objective=lambda s: s[1] + s[2]):
    """Band chosen on the other folds: the cheapest band (widest margin, fewest LLM labels) whose training
    objective (macro-F1 without Princ + exact match) is within `tol` of the best band on those folds."""
    pred, sent, chosen = [None] * len(T.keys), np.zeros(len(T.keys), bool), {}
    runs = {b: cascade(T, b) for b in BANDS}
    for f in np.unique(T.fold):
        tr, te = np.flatnonzero(T.fold != f), np.flatnonzero(T.fold == f)
        val = {b: objective(scores([T.gold[i] for i in tr], [runs[b][0][i] for i in tr], T.labels)) for b in BANDS}
        best = max(b for b in BANDS if val[b] >= max(val.values()) - tol)
        chosen[int(f)] = best
        for i in te:
            pred[i], sent[i] = runs[best][0][i], runs[best][1][i]
    return pred, sent, T.tok[sent].sum() / len(T.keys), chosen


# ---------------------------------------------------------------- commands
def cmd_complementarita(args):
    local, llm = load(args.local), load(args.llm)
    print(f"LLM: {Path(args.llm).name}")
    for task in args.tasks:
        T = Task(task, local, llm)
        lr = np.array([g == l for g, l in zip(T.gold, T.local)])
        pr = np.array([g == p for g, p in zip(T.gold, T.llm)])
        oracle = [T.llm[i] if pr[i] and not lr[i] else T.local[i] for i in range(len(T.keys))]
        print(f"\n{task} ({len(T.keys)} passaggi)          macroF1  senzaPrinc  exact   token")
        for name, P, tok in (("locale", T.local, 0), ("LLM", T.llm, T.tok.mean()), ("oracolo locale|LLM", oracle, None)):
            s = scores(T.gold, P, T.labels)
            print(f"  {name:28s} {s[0]:.3f}    {s[1]:.3f}    {s[2]:.3f}   {'' if tok is None else f'{tok:.0f}'}")
        print(f"  giusti entrambi {int((lr & pr).sum())}, solo locale {int((lr & ~pr).sum())}, "
              f"solo LLM {int((~lr & pr).sum())}, nessuno {int((~lr & ~pr).sum())}; "
              f"l'oracolo manda all'LLM il {(pr & ~lr).mean():.1%} dei passaggi")
        f_loc, f_llm = per_label_f1(T.gold, T.local, T.labels), per_label_f1(T.gold, T.llm, T.labels)
        print("  F1 per etichetta (locale / LLM): " + "  ".join(f"{l} {f_loc[l]:.2f}/{f_llm[l]:.2f}" for l in T.labels))


def cmd_calibrazione(args):
    local = load(args.local)
    for task in args.tasks:
        T = Task(task, local, None)
        err = np.array([g != l for g, l in zip(T.gold, T.local)])
        conf = T.confidence()
        print(f"\n{task}: errore del locale per confidenza del passaggio (prodotto di max(p, 1-p))")
        for lo, hi in ((0, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.01)):
            m = (conf >= lo) & (conf < hi)
            if m.any():
                print(f"  [{lo:.2f}, {hi:.2f})  n={m.sum():5d}  errore {err[m].mean():.2f}")
        print(f"{task}: errore per singola etichetta in base a p")
        G = np.array([[l in g for l in T.labels] for g in T.gold])
        D = np.array([[l in d for l in T.labels] for d in T.local])
        for lo, hi in ((0, .1), (.1, .3), (.3, .7), (.7, .9), (.9, 1.01)):
            m = (T.p >= lo) & (T.p < hi)
            if m.any():
                print(f"  p in [{lo:.1f}, {hi:.1f})  n={m.sum():5d}  errore {(G != D)[m].mean():.3f}")


def cmd_curva(args):
    local, llm = load(args.local), load(args.llm)
    rows = []
    print(f"LLM: {Path(args.llm).name}")
    for task in args.tasks:
        T = Task(task, local, llm)
        print(f"\n{task} ({len(T.keys)} passaggi)")
        print(f"  {'banda':>8s} {'all LLM':>8s} {'token':>6s}  macroF1  senzaPrinc  exact")
        base = scores(T.gold, T.local, T.labels)
        print(f"  {'locale':>8s} {0:8.1%} {0:6.0f}  {base[0]:.3f}    {base[1]:.3f}    {base[2]:.3f}")
        rows.append([task, "locale", "", 0, 0, *base])
        for b in BANDS[1:]:
            pred, sent, tok = cascade(T, b)
            s = scores(T.gold, pred, T.labels)
            print(f"  {f'({b:.2f},{1-b:.2f})':>8s} {sent.mean():8.1%} {tok:6.0f}  {s[0]:.3f}    {s[1]:.3f}    {s[2]:.3f}")
            rows.append([task, "banda", b, sent.mean(), tok, *s])
        s = scores(T.gold, T.llm, T.labels)
        print(f"  {'solo LLM':>8s} {1:8.1%} {T.tok.mean():6.0f}  {s[0]:.3f}    {s[1]:.3f}    {s[2]:.3f}")
        rows.append([task, "solo LLM", "", 1, T.tok.mean(), *s])
        pred, sent, tok, chosen = cascade_cv(T, tol=args.tol)
        s = scores(T.gold, pred, T.labels)
        lo, hi = bootstrap_diff(T, T.local, pred, n=args.bootstrap)
        print(f"  banda scelta sui fold di training {chosen}: all'LLM {sent.mean():.1%}, {tok:.0f} token, "
              f"macroF1 {s[0]:.3f}, senza Princ {s[1]:.3f}, exact {s[2]:.3f}")
        print(f"    differenza dal locale, IC95 per sentenza: macroF1 [{lo[0]:+.3f}, {hi[0]:+.3f}]  "
              f"senza Princ [{lo[1]:+.3f}, {hi[1]:+.3f}]  exact [{lo[2]:+.3f}, {hi[2]:+.3f}]")
        rows.append([task, "cascata CV", json.dumps(chosen), sent.mean(), tok, *s])
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["task", "politica", "banda", "quota_llm", "token", "macro_f1", "macro_f1_senza_princ", "exact"])
            w.writerows([[round(x, 4) if isinstance(x, float) else x for x in r] for r in rows])
        print(f"\nCSV scritto in {args.csv}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cascata guidata dalla confidenza: locale + LLM sulle sole etichette incerte")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("complementarita", cmd_complementarita), ("calibrazione", cmd_calibrazione), ("curva", cmd_curva)):
        p = sub.add_parser(name)
        p.add_argument("--local", default=str(ROOT / "results" / "nollm_predictions.jsonl"))
        p.add_argument("--tasks", nargs="+", default=["type", "scheme"], choices=list(LABELS))
        if name != "calibrazione":
            p.add_argument("--llm", required=True, help="run completo con LLM (es. results/config9_finale_gemini35.jsonl)")
        if name == "curva":
            p.add_argument("--csv")
            p.add_argument("--bootstrap", type=int, default=1000)
            p.add_argument("--tol", type=float, default=0.01,
                           help="tolleranza sulla qualita di training per preferire una banda piu economica")
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
