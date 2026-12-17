"""Ceiling-aware cascade ("regola del tetto umano").

Idea: do not pay the LLM to improve a decision that is already as good as a human expert's. A label left
uncertain by the band goes to the LLM only if, on the TRAINING folds, the no-LLM classifier is not demonstrably
at the level of two experts, i.e. if the one-sided lower confidence bound of its F1 (bootstrap by judgment) is
below the human ceiling. The ceiling is, by default, the F1 of one expert measured against the other, derived from
the inter-annotator Cohen's kappa published with the corpus (Grundler et al. 2022, Table 2); after the expert
study it can be the F1 of an independent expert against the gold (--tetto-file).
Nothing is chosen on the test fold.

Commands
  tabella  per label: kappa, expert-vs-expert F1, F1 of the local classifier, of the LLM runs and of a cascade
           run, plus the errors that every system gets wrong in the same way ("unanimous")
  simula   offline cascade with the ceiling rule, on the answers of a real cascade run (--run) or of a full LLM
           run with a band (--llm); labels chosen on the training folds; 95% CI by judgment
  valuta   a real run (e.g. finale.py ibrido --tetto): quality, passages sent, measured tokens, CI against local
           and against another run

Examples (from the demosthenes folder)
  python router_study/tetto.py tabella --llm <run con type e scheme> --run <esecuzione reale dell'ibrido>
  python router_study/tetto.py simula --llm results/config9_finale_gemini35.jsonl --band 0.3 --tasks scheme
  python router_study/tetto.py valuta --run results/ibrido_gemini.jsonl --confronta results/ibrido_minimax.jsonl

Only numpy is needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"type": ["F", "L"], "scheme": ["Aut", "Class", "Itpr", "Prec", "Princ", "Rule"]}
# Cohen's kappa between the two annotators (Grundler et al. 2022, Table 2): schemes on 10 judgments, type on premises
KAPPA = {"Rule": 0.93, "Prec": 0.88, "Aut": 0.79, "Itpr": 0.46, "Princ": 0.43, "Class": 0.00, "F": 0.87, "L": 0.82}


# ---------------------------------------------------------------- ceiling
def expert_f1(kappa, prevalence):
    """F1 of one annotator measured against the other, from Cohen's kappa and the label prevalence, assuming both
    annotators use the label with the same frequency."""
    pi = float(prevalence)
    if pi <= 0 or pi >= 1:
        return float("nan")
    pe = pi ** 2 + (1 - pi) ** 2
    po = kappa * (1 - pe) + pe
    both = (po - 1 + 2 * pi) / 2  # share of passages both annotators mark with the label
    return max(both, 0.0) / pi


class Ceiling:
    """Human ceiling per label: from the published kappa (default) or measured by the expert study."""

    def __init__(self, path=None, min_positives=10):
        self.measured = None
        if path:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            pos = data.get("positivi", {})
            # a label measured on too few annotated cases falls back to the kappa
            self.measured = {l: float(v) for l, v in data["ceiling"].items()
                             if v is not None and pos.get(l, min_positives) >= min_positives}
            fallback = sorted(set(data["ceiling"]) - set(self.measured))
            self.source = f"misurato ({Path(path).name})" + (f", dal kappa per {', '.join(fallback)}" if fallback else "")
        else:
            self.source = "kappa pubblicato (Grundler et al. 2022)"

    def __call__(self, label, prevalence):
        if self.measured is not None and label in self.measured:
            return self.measured[label]
        return expert_f1(KAPPA[label], prevalence)


def f1(gold, pred):
    tp = int((gold & pred).sum()); fp = int((~gold & pred).sum()); fn = int((gold & ~pred).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def labels_below_ceiling(G, D, doc, train, labels, ceiling, level=0.95, n_boot=1000, seed=0):
    """Labels for which the local classifier is NOT demonstrably at the human ceiling on the training rows:
    the (1 - level) percentile of its F1 over judgment-level bootstrap samples is below the ceiling.
    G, D: bool arrays (passages x labels) with gold and local decisions; doc: judgment of each passage."""
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(train)
    docs = np.unique(doc[rows])
    by_doc = {d: rows[doc[rows] == d] for d in docs}
    samples = [np.concatenate([by_doc[d] for d in rng.choice(docs, len(docs))]) for _ in range(n_boot)]
    out, detail = [], {}
    for j, lab in enumerate(labels):
        boot = np.array([f1(G[s, j], D[s, j]) for s in samples])
        lower = float(np.nanpercentile(boot, 100 * (1 - level))) if np.isfinite(boot).any() else float("nan")
        top = ceiling(lab, G[rows, j].mean())
        detail[lab] = {"f1": round(f1(G[rows, j], D[rows, j]), 3), "limite_inferiore": round(lower, 3),
                       "tetto": round(top, 3)}
        if not (lower >= top):  # nan (no positives) counts as "not demonstrably at the ceiling"
            out.append(lab)
    return out, detail


def allowed_by_fold(local_records, task, ceiling, level=0.95, n_boot=1000, seed=0):
    """{fold: labels still below the ceiling}, each fold decided only from the other folds. local_records is the
    content of nollm_predictions.jsonl (out-of-fold predictions for every passage)."""
    labels = LABELS[task]
    recs = [r for r in local_records if r["task"] == task]
    G = np.array([[l in r["gold"] for l in labels] for r in recs])
    D = np.array([[l in r["labels"] for l in labels] for r in recs])
    fold = np.array([int(r["fold"]) for r in recs])
    doc = np.array([r["key"].split(":")[0] for r in recs])
    allowed, details = {}, {}
    for f in np.unique(fold):
        allowed[int(f)], details[int(f)] = labels_below_ceiling(G, D, doc, fold != f, labels, ceiling, level, n_boot, seed)
    return allowed, details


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


def scores(G, D, labels):
    """(macro-F1, macro-F1 without Princ, exact match) on bool arrays."""
    per = np.array([f1(G[:, j], D[:, j]) for j in range(len(labels))])
    main = [j for j, l in enumerate(labels) if l != "Princ"]
    return float(np.nanmean(per)), float(np.nanmean(per[main])), float((G == D).all(1).mean())


def as_matrix(recs, keys, labels, field="labels"):
    return np.array([[l in recs[k][field] for l in labels] for k in keys])


def bootstrap_ci(G, A, B, doc, labels, n=2000, seed=0):
    """95% CI of scores(A) - scores(B), resampling whole judgments."""
    rng = np.random.default_rng(seed)
    docs = np.unique(doc)
    idx = {d: np.flatnonzero(doc == d) for d in docs}
    diff = []
    for _ in range(n):
        s = np.concatenate([idx[d] for d in rng.choice(docs, len(docs))])
        diff.append(np.subtract(scores(G[s], A[s], labels), scores(G[s], B[s], labels)))
    diff = np.array(diff)
    return np.nanpercentile(diff, 2.5, axis=0), np.nanpercentile(diff, 97.5, axis=0)


def fmt_ci(lo, hi):
    return (f"macroF1 [{lo[0]:+.3f}, {hi[0]:+.3f}]  senza Princ [{lo[1]:+.3f}, {hi[1]:+.3f}]  "
            f"exact [{lo[2]:+.3f}, {hi[2]:+.3f}]")


# ---------------------------------------------------------------- commands
def cmd_tabella(args):
    local = load(args.local)
    runs = {Path(p).stem.replace("full_", ""): load(p) for p in args.llm}
    cascade = load(args.run) if args.run else None
    ceiling = Ceiling(args.tetto_file)
    print(f"Tetto umano: {ceiling.source}")
    for task in args.tasks:
        labels = LABELS[task]
        keys = sorted(k for k in local if k[0] == task and all(k in r for r in runs.values()))
        G = as_matrix(local, keys, labels, "gold"); L = as_matrix(local, keys, labels)
        R = {n: as_matrix(r, keys, labels) for n, r in runs.items()}
        if cascade:
            R["cascata"] = as_matrix(cascade, keys, labels)
        names = list(R)
        print(f"\n{task} ({len(keys)} passaggi)")
        print(f"  {'etichetta':9s} {'kappa':>5s} {'freq':>6s} {'tetto F1':>8s}  {'locale':>6s} " + " ".join(f"{n[:12]:>12s}" for n in names)
              + "   errori unanimi del locale")
        llm_names = [n for n in names if n != "cascata"]
        for j, lab in enumerate(labels):
            g = G[:, j]
            err = L[:, j] != g
            unanimous = err & np.all([R[n][:, j] == L[:, j] for n in llm_names], axis=0) if llm_names else err & False
            print(f"  {lab:9s} {KAPPA[lab]:5.2f} {g.mean():6.3f} {ceiling(lab, g.mean()):8.2f}  {f1(g, L[:, j]):6.2f} "
                  + " ".join(f"{f1(g, R[n][:, j]):12.2f}" for n in names)
                  + f"   {int(unanimous.sum())}/{int(err.sum())}")
        errL = ~(L == G).all(1)
        if llm_names:
            same = errL & np.all([(R[n] == L).all(1) for n in llm_names], axis=0)
            print(f"  passaggi sbagliati dal locale: {int(errL.sum())}; con la stessa risposta sbagliata in tutti i run LLM "
                  f"({', '.join(llm_names)}): {int(same.sum())} ({same.sum() / max(errL.sum(), 1):.0%})")


def _simulation_inputs(args, task, local):
    """Aligned arrays for a task: gold, local decisions, uncertain labels, LLM decisions, tokens, folds, judgments."""
    labels = LABELS[task]
    if args.run:
        run = load(args.run)
        keys = sorted(k for k in local if k[0] == task and k in run)
        U = np.array([[run[k]["decided_by"] == "llm" and l in (run[k].get("label_gate") or {}).get("undecided", [])
                       for l in labels] for k in keys])
        M = as_matrix(run, keys, labels)
        tok = np.array([run[k].get("total_tokens") or 0 for k in keys], float)
        source = f"risposte della cascata reale {Path(args.run).name}"
    else:
        run = load(args.llm)
        keys = sorted(k for k in local if k[0] == task and k in run)
        P = np.array([[local[k]["probabilities"].get(l, 0.0) for l in labels] for k in keys])
        U = (P > args.band) & (P < 1 - args.band)
        M = as_matrix(run, keys, labels)
        called = np.array([run[k]["decided_by"] == "llm" for k in keys])
        tok = np.array([run[k].get("total_tokens") or 0 for k in keys], float)
        tok[~called] = tok[called].mean() if called.any() else 0.0
        source = f"risposte del run completo {Path(args.llm).name} con banda ({args.band}, {1 - args.band})"
    G = as_matrix(local, keys, labels, "gold"); L = as_matrix(local, keys, labels)
    fold = np.array([int(local[k]["fold"]) for k in keys]); doc = np.array([k[1].split(":")[0] for k in keys])
    return labels, keys, G, L, U, M, tok, fold, doc, source


def cmd_simula(args):
    if bool(args.run) == bool(args.llm):
        raise SystemExit("indica --run (cascata reale) oppure --llm (run completo, con --band)")
    local = load(args.local)
    records = [r for r in local.values()]
    ceiling = Ceiling(args.tetto_file)
    print(f"Tetto umano: {ceiling.source}; livello di confidenza {args.livello}")
    for task in args.tasks:
        labels, keys, G, L, U, M, tok, fold, doc, source = _simulation_inputs(args, task, local)
        allowed, details = allowed_by_fold(records, task, ceiling, args.livello, args.bootstrap_tetto, args.seed)
        mask = np.array([[l in allowed[int(f)] for l in labels] for f in fold])
        policies = {"solo locale": np.zeros_like(U), "cascata (banda)": U, "cascata + regola del tetto": U & mask}
        print(f"\n{task} ({len(keys)} passaggi), {source}")
        print("  etichette ancora sotto il tetto (decise sui fold di training):")
        for f in sorted(allowed):
            print(f"    fold {f}: {', '.join(allowed[f]) or '-'}")
        if args.dettagli:
            for f in sorted(details):
                print(f"    fold {f}: " + "  ".join(f"{l} F1 {d['f1']:.2f} (lim. {d['limite_inferiore']:.2f}) tetto {d['tetto']:.2f}"
                                                for l, d in details[f].items()))
        print(f"  {'politica':30s} {'all LLM':>8s} {'token':>6s}  macroF1  senzaPrinc  exact")
        preds = {}
        for name, send in policies.items():
            D = np.where(send, M, L); preds[name] = D
            sent = send.any(1)
            s = scores(G, D, labels)
            print(f"  {name:30s} {sent.mean():8.1%} {tok[sent].sum() / len(keys):6.0f}  {s[0]:.3f}    {s[1]:.3f}    {s[2]:.3f}")
        D = preds["cascata + regola del tetto"]
        for other in ("cascata (banda)", "solo locale"):
            lo, hi = bootstrap_ci(G, D, preds[other], doc, labels, n=args.bootstrap, seed=args.seed)
            print(f"  IC95 (tetto - {other}): {fmt_ci(lo, hi)}")
        ch = (U & (M != L)); corr = ch & (M == G); brok = ch & (M != G)
        kept = U & ~mask
        print("  etichette incerte lasciate al locale dalla regola: "
              + ", ".join(f"{l} {int(kept[:, j].sum())} (l'LLM ne avrebbe corrette {int((kept & corr)[:, j].sum())} e guastate "
                          f"{int((kept & brok)[:, j].sum())})" for j, l in enumerate(labels) if kept[:, j].any()))


def cmd_valuta(args):
    local = load(args.local)
    run = load(args.run)
    other = load(args.confronta) if args.confronta else None
    print(f"Run: {Path(args.run).name}" + (f"  (confronto con {Path(args.confronta).name})" if other else ""))
    for task in args.tasks:
        labels = LABELS[task]
        keys = sorted(k for k in local if k[0] == task and k in run and (other is None or k in other))
        if not keys:
            print(f"\n{task}: nessun passaggio nel run"); continue
        G = as_matrix(local, keys, labels, "gold"); L = as_matrix(local, keys, labels); D = as_matrix(run, keys, labels)
        doc = np.array([k[1].split(":")[0] for k in keys])
        sent = np.array([run[k]["decided_by"] == "llm" for k in keys])
        tok = np.array([run[k].get("total_tokens") or 0 for k in keys], float)
        print(f"\n{task} ({len(keys)} passaggi): all'LLM {sent.mean():.1%}, token misurati {tok.sum() / len(keys):.0f} per passaggio")
        rows = [("solo locale", L), ("run", D)]
        if other:
            rows.append(("confronto", as_matrix(other, keys, labels)))
        for name, P in rows:
            s = scores(G, P, labels)
            print(f"  {name:12s} macroF1 {s[0]:.3f}  senza Princ {s[1]:.3f}  exact {s[2]:.3f}")
        lo, hi = bootstrap_ci(G, D, L, doc, labels, n=args.bootstrap)
        print(f"  IC95 (run - locale): {fmt_ci(lo, hi)}")
        if other:
            lo, hi = bootstrap_ci(G, D, as_matrix(other, keys, labels), doc, labels, n=args.bootstrap)
            print(f"  IC95 (run - confronto): {fmt_ci(lo, hi)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cascata con la regola del tetto umano")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("tabella", cmd_tabella), ("simula", cmd_simula), ("valuta", cmd_valuta)):
        p = sub.add_parser(name)
        p.add_argument("--local", default=str(ROOT / "results" / "nollm_predictions.jsonl"))
        p.add_argument("--tasks", nargs="+", default=["scheme", "type"], choices=list(LABELS))
        p.add_argument("--bootstrap", type=int, default=2000, help="repliche per gli IC95 (default 2000)")
        p.set_defaults(fn=fn)
        if name in ("tabella", "simula"):
            p.add_argument("--tetto-file", help="JSON con un tetto misurato (default: dal kappa)")
        if name == "tabella":
            p.add_argument("--llm", nargs="+", required=True,
                           help="run completi con LLM, ciascuno con type e scheme negli stessi passaggi")
            p.add_argument("--run", required=True, help="esecuzione reale del sistema ibrido")
        if name == "simula":
            p.add_argument("--run", help="cascata reale: si usano le sue risposte sulle etichette incerte")
            p.add_argument("--llm", help="run completo con LLM: le incerte si ricavano da --band")
            p.add_argument("--band", type=float, default=0.3)
            p.add_argument("--livello", type=float, default=0.95, help="confidenza del limite inferiore (default 0.95)")
            p.add_argument("--bootstrap-tetto", type=int, default=1000)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--dettagli", action="store_true", help="stampa F1, limite inferiore e tetto per fold")
        if name == "valuta":
            p.add_argument("--run", required=True)
            p.add_argument("--confronta", help="un altro run da confrontare (es. results/ibrido_minimax.jsonl)")
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
