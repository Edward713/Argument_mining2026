# No-LLM classifier for type and scheme (zero Gemini calls).
# Final probability per label = mean of three models, all trained on the training folds only:
#   1) the label gate of bm25_legalbert_best_v3 (rag_label_gate.py), unchanged;
#   2) stage A: logistic regression over a TF-IDF model (logistic regression, LinearSVC or both: --tfidf),
#      an embedding probe (legal-bert-small only) and regex markers;
#   3) stage B: gradient boosting over stage-A predictions of the passage and of its neighbours in the judgment
#      (previous/next argumentative span), so runs of Class/Prec/Rule passages are recognised.
# scheme: labels with p >= 0.5 (at least one); type: the most likely label set (F, L or F+L) from a small powerset model.
# Evaluation is nested and grouped by fold: predictions for fold k come from models that never saw fold k, and every
# second-level model/threshold is fitted on out-of-fold predictions of the training folds.
#
#   python rag_nollm.py eval                       # all held-out passages + the 100-passage sample of `llm --limit 100`
#   python rag_nollm.py eval --tfidf svc           # LinearSVC instead of logistic regression on TF-IDF (or: both)
#
# Needs scikit-learn (installed with sentence-transformers) and the embeddings already in .rag_cache.
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from pre_agent import load_dataset_from_folder
from rag_compare import BASE_DIR, SEED, select_targets
from rag_mod.rag_label_gate import marker_vector
from rag_mod.rag_smart import DEFAULT_MARKER_BIAS
from rag_ranking_compare import make_ranking_retriever

try:
    from scipy import sparse
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
except ImportError:  # pragma: no cover
    raise SystemExit("rag_nollm.py needs scikit-learn: pip install scikit-learn")

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

LABELS = {"type": ["F", "L"], "scheme": ["Aut", "Class", "Itpr", "Prec", "Princ", "Rule"]}
MAIN = {"type": ["F", "L"], "scheme": ["Aut", "Class", "Itpr", "Prec", "Rule"]}  # Princ (16 cases) reported apart
COLUMN = {"type": "type", "scheme": "schemes"}
EMBEDDINGS = {"lbs": "nlpaueb/legal-bert-small-uncased"}  # Legal-BERT embeddings
# Modello sul TF-IDF nel primo livello: regressione logistica (default), LinearSVC o entrambi
TFIDF_CHOICES = {"logreg": ["tfidf"], "svc": ["svc_tfidf"], "both": ["tfidf", "svc_tfidf"]}


def level1_names(tfidf):
    """Modelli di primo livello usati dallo stadio A (e, per type, come P(L) dei vicini nello stadio B di scheme)."""
    return TFIDF_CHOICES[tfidf] + ["emb_lbs", "mark"]


# ---------------------------------------------------------------- data
class Corpus:
    def __init__(self, folder, cache_dir):
        self.df = load_dataset_from_folder(folder)
        docs = self.df["text"].fillna("").astype(str).tolist()
        self.emb = {}
        for key, name in EMBEDDINGS.items():
            digest = hashlib.sha256(json.dumps({"version": 1, "model": name, "texts": docs},
                                               ensure_ascii=False).encode("utf-8")).hexdigest()
            path = Path(cache_dir) / (digest + ".npy")
            if path.exists():
                self.emb[key] = np.load(path)
        if "lbs" not in self.emb:
            raise SystemExit("Embedding legal-bert-small non trovati in .rag_cache: esegui prima la pipeline RAG "
                             "con DEMOSTHENES_EMBEDDING_MODEL=nlpaueb/legal-bert-small-uncased.")
        df = self.df.assign(row=np.arange(len(self.df)), key=self.df["file"] + ":" + self.df["id"].astype(str))
        arg = df[df["element"].isin(["prem", "conc"]) & df["text"].fillna("").str.strip().ne("")].copy()
        arg["_start"] = arg["start"].astype(float)
        self.arg = arg.sort_values(["file", "_start", "row"]).reset_index(drop=True)
        a = self.arg
        self.n = len(a)
        self.fold = a["split"].to_numpy().astype(int)
        self.text = a["text"].astype(str).tolist()
        self.keys = a["key"].to_numpy()
        self.file = a["file"].astype(str).to_numpy()
        self.file_code = a["file"].astype("category").cat.codes.to_numpy()
        rows = a["row"].to_numpy()
        self.E = {k: v[rows] for k, v in self.emb.items()}
        self.mark = np.array([marker_vector(t) for t in self.text])
        self.is_conc = (a["element"].to_numpy() == "conc").astype(float)
        self.prev = np.full(self.n, -1)
        self.next = np.full(self.n, -1)
        for _, ix in a.groupby("file").indices.items():
            ix = np.sort(ix)
            self.prev[ix[1:]] = ix[:-1]
            self.next[ix[:-1]] = ix[1:]
        pos = a.groupby("file").cumcount().to_numpy()
        size = a.groupby("file")["row"].transform("size").to_numpy()
        self.position = pos / np.maximum(size - 1, 1)

    def task(self, task):
        labels = LABELS[task]
        col = COLUMN[task]
        Y = np.array([[l in set(v) for l in labels] for v in self.arg[col]], dtype=int)
        M = self.arg[col].map(bool).to_numpy()
        return labels, Y, M

    def shift(self, A, steps):
        idx = np.arange(self.n)
        step = self.next if steps > 0 else self.prev
        for _ in range(abs(steps)):
            idx = np.where(idx >= 0, step[np.maximum(idx, 0)], -1)
        out = np.zeros_like(A, dtype=float)
        ok = idx >= 0
        out[ok] = A[idx[ok]]
        return out, ok.astype(float)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def lr_fit(X, y, C):
    if y.sum() < 2 or y.sum() > len(y) - 2:
        prior = float(y.mean())
        return lambda Z: np.full(Z.shape[0], prior)
    model = LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(X, y)
    return lambda Z: model.predict_proba(Z)[:, 1]


def decode(P, threshold=0.5):
    D = (P >= threshold).astype(int)
    empty = D.sum(1) == 0
    D[empty, P[empty].argmax(1)] = 1
    return D


# ---------------------------------------------------------------- level 1 (fit(train rows) -> predict(rows))
def tfidf_learner(C, idx, Y):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=120000)
    train = [C.text[i] for i in idx]
    X = sparse.hstack([words.fit_transform(train), chars.fit_transform(train)]).tocsr()
    fits = [lr_fit(X, Y[idx, j], 4.0) for j in range(Y.shape[1])]

    def predict(jdx):
        texts = [C.text[i] for i in jdx]
        Z = sparse.hstack([words.transform(texts), chars.transform(texts)]).tocsr()
        return np.column_stack([f(Z) for f in fits])
    return predict


def svc_tfidf_learner(C, idx, Y):
    """LinearSVC sullo stesso TF-IDF di tfidf_learner, con class_weight bilanciato. Le probabilità vengono dalla
    calibrazione sigmoide (Platt) su fold di training diversi da quelli usati per addestrare la SVM (GroupKFold
    per fold), così passaggi della stessa sentenza non finiscono sia nell'addestramento sia nella calibrazione."""
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=120000)
    train = [C.text[i] for i in idx]
    X = sparse.hstack([words.fit_transform(train), chars.fit_transform(train)]).tocsr()
    groups = C.fold[idx]
    n_groups = len(set(groups.tolist()))
    fits = []
    for j in range(Y.shape[1]):
        y = Y[idx, j]
        prior = float(y.mean())
        splits = list(GroupKFold(n_splits=min(3, n_groups)).split(X, y, groups)) if n_groups >= 2 else []
        if (y.sum() < 6 or y.sum() > len(y) - 6 or not splits
                or any(len(set(y[tr].tolist())) < 2 or len(set(y[te].tolist())) < 2 for tr, te in splits)):
            fits.append(lambda Z, p=prior: np.full(Z.shape[0], p))
            continue
        model = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"),
                                       method="sigmoid", cv=splits).fit(X, y)
        fits.append(lambda Z, m=model: m.predict_proba(Z)[:, 1])

    def predict(jdx):
        texts = [C.text[i] for i in jdx]
        Z = sparse.hstack([words.transform(texts), chars.transform(texts)]).tocsr()
        return np.column_stack([f(Z) for f in fits])
    return predict


def embedding_learner(key):
    def learner(C, idx, Y):
        X = C.E[key]
        scaler = StandardScaler().fit(X[idx])
        Xt = scaler.transform(X[idx])
        fits = [lr_fit(Xt, Y[idx, j], 0.01) for j in range(Y.shape[1])]
        return lambda jdx: np.column_stack([f(scaler.transform(X[jdx])) for f in fits])
    return learner


def marker_learner(C, idx, Y):
    fits = [lr_fit(C.mark[idx], Y[idx, j], 1.0) for j in range(Y.shape[1])]
    return lambda jdx: np.column_stack([f(C.mark[jdx]) for f in fits])


def nested(C, learner, Y, M, k):
    """Probabilities for every span: fold k from a model trained on folds != k, training fold g from a model trained
    on folds not in {k, g} (so second-level models see only out-of-fold inputs)."""
    out = np.zeros((C.n, Y.shape[1]))
    for g in [k] + [g for g in range(1, 6) if g != k]:
        train = np.flatnonzero(M & (C.fold != k) & (C.fold != g))
        rows = np.flatnonzero(C.fold == g)
        out[rows] = learner(C, train, Y)(rows)
    return out


def nested_gate(C, folder):
    """Label-gate probabilities (bm25_legalbert_best_v3) in the same nested scheme: for an inner fold g the gate is
    built with fold g relabelled as the hold-out fold, so it is trained on the remaining three folds."""
    df0 = C.df
    lbs = C.emb["lbs"]
    by_text = {}
    for t, r in zip(df0["text"].astype(str), range(len(df0))):
        by_text.setdefault(t.strip(), r)

    class CachedEncoder:  # same vectors as SentenceTransformer(legal-bert-small), read from .rag_cache
        def encode(self, texts):
            return np.array([lbs[by_text[str(t).strip()]] for t in texts])

    res = {t: {k: np.zeros((C.n, len(LABELS[t]))) for k in range(1, 6)} for t in LABELS}
    for k in range(1, 6):
        for g in [k] + [g for g in range(1, 6) if g != k]:
            df = df0 if g == k else df0.assign(split=df0["split"].where(df0["split"] != g, k))
            retriever = make_ranking_retriever(
                df, CachedEncoder(), lbs, True, ranking_mode="bm25_legalbert_best_v3", holdout_fold=k,
                strategy="hybrid", top_k=5, pool_size=10, gate_precision=0.9, marker_bias=DEFAULT_MARKER_BIAS,
                enable_gate=True, query_cache={}, label_gate_f1=0.85, label_gate_leak=0.05,
                label_gate=True)  # il gate per etichetta fa parte del classificatore senza LLM (le configurazioni con LLM non lo usano)
            rows = np.flatnonzero(C.fold == g)
            for task in LABELS:
                gate = retriever.label_gate_for(task)
                for i in rows:
                    p, _ = gate.probabilities(C.text[i], C.file[i])
                    res[task][k][i] = [p[gate.names.index(l)] if l in gate.names else 0.0 for l in LABELS[task]]
        print(f"[gate] fold {k} pronto", file=sys.stderr, flush=True)
    return res


def level1(C, folder, cache, tfidf="logreg"):
    # cache keyed on passages, labels and available embeddings, so it is rebuilt if the corpus changes.
    # È incrementale: si calcolano (e si aggiungono alla cache) solo i modelli che mancano.
    digest = hashlib.sha256(json.dumps({"v": 1, "keys": C.keys.tolist(), "text": C.text, "emb": sorted(C.E),
                                        "type": C.arg["type"].map(list).tolist(),
                                        "scheme": C.arg["schemes"].map(list).tolist()},
                                       ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    path = Path(cache) / f"nollm_level1_{digest}.npz" if cache else None
    out = {}
    if path and path.exists():
        saved = np.load(path)
        out = {tuple(name.split("|")): saved[name] for name in saved.files}
    learners = {"tfidf": tfidf_learner, "svc_tfidf": svc_tfidf_learner, "mark": marker_learner}
    learners.update({"emb_" + k: embedding_learner(k) for k in C.E})
    wanted = [n for n in learners if n not in ("tfidf", "svc_tfidf") or n in TFIDF_CHOICES[tfidf]]
    changed = False
    for task in LABELS:
        _, Y, M = C.task(task)
        for name in wanted:
            if all((task, name, str(k)) in out for k in range(1, 6)):
                continue
            started = time.time()
            for k in range(1, 6):
                out[(task, name, str(k))] = nested(C, learners[name], Y, M, k)
            changed = True
            print(f"[level-1] {task} {name} {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    if not all((task, "gate", str(k)) in out for task in LABELS for k in range(1, 6)):
        gate = nested_gate(C, folder)
        for task in LABELS:
            for k in range(1, 6):
                out[(task, "gate", str(k))] = gate[task][k]
        changed = True
    if path and changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{"|".join(key): value for key, value in out.items()})
    return out


# ---------------------------------------------------------------- stage A / stage B
def fit_lr_stack(X, Y, idx, C=0.3):
    scaler = StandardScaler().fit(X[idx])
    fits = [lr_fit(scaler.transform(X[idx]), Y[idx, j], C) for j in range(Y.shape[1])]
    return lambda jdx: np.column_stack([f(scaler.transform(X[jdx])) for f in fits])


def fit_boosting(X, Y, idx):
    fits = []
    for j in range(Y.shape[1]):
        y = Y[idx, j]
        if y.sum() < 5:
            fits.append(lambda Z, p=y.mean(): np.full(len(Z), p))
            continue
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                               min_samples_leaf=20, l2_regularization=1.0,
                                               random_state=0).fit(X[idx], y)
        fits.append(lambda Z, m=model: m.predict_proba(Z)[:, 1])
    return lambda jdx: np.column_stack([f(X[jdx]) for f in fits])


def stage(C, X, Y, M, k, fitter):
    P = np.zeros((C.n, Y.shape[1]))
    train = np.flatnonzero(M & (C.fold != k))
    for g in [k] + [g for g in range(1, 6) if g != k]:
        fit_rows = train if g == k else train[C.fold[train] != g]
        rows = np.flatnonzero(C.fold == g)
        P[rows] = fitter(X, Y, fit_rows)(rows)
    return P


ANAPHORA = re.compile(
    r"\b(?:that|this|those|these|the said|the same)\s+(?:judgment|judgments|case-law|provision|provisions|article|"
    r"regulation|concept|test|criteri(?:on|a)|conditions?|principle|directive|rule|case|decision|reasoning|"
    r"interpretation)\b|\bthe Court (?:also )?(?:found|held|stated|ruled|observed|pointed out|noted)\b"
    r"|\bin those circumstances\b|\bthe latter\b|\bto that effect\b", re.I)
MARKER_NAMES = ["article", "treaty_reg", "case_cite", "judgment_of", "caselaw", "that_judgment", "advocate_general",
                "paragraph", "it_follows", "concept", "condition", "principle", "named_principle", "purpose",
                "present_judgment", "case_at_issue", "general_court", "general_court_did", "party_submits",
                "unfounded", "modal", "national", "T_Caso", "T_Tribunale", "T_Norma", "T_Precedente", "T_AG",
                "T_Regola", "S_Rule", "S_Prec", "S_Aut", "S_Class", "S_Princ"]


def context_features(C, PA, PL):
    col = {n: i for i, n in enumerate(MARKER_NAMES)}
    own = C.mark[:, [col[n] for n in ["S_Rule", "S_Prec", "S_Aut", "S_Class", "article", "case_cite", "judgment_of",
                                      "caselaw", "that_judgment", "advocate_general", "concept", "condition",
                                      "present_judgment", "case_at_issue", "general_court"]]]
    own_source = C.mark[:, [col[n] for n in ["S_Rule", "S_Prec", "S_Aut", "article", "case_cite", "judgment_of",
                                             "advocate_general"]]].max(1)
    anaphora = np.array([bool(ANAPHORA.search(t)) for t in C.text], dtype=float)
    feats = [logit(PA)]
    for s in (-1, 1):
        Ps, ok = C.shift(PA, s)
        Ls, _ = C.shift(PL[:, None], s)
        cs, _ = C.shift(C.is_conc, s)
        Ps = np.where(ok[:, None] > 0, Ps, 0.0)
        feats += [logit(np.where(ok[:, None] > 0, Ps, 0.5)), ok[:, None], Ls, cs[:, None]]
        if s == -1:
            prev_legal = Ps * Ls  # previous passage's labels count only if it looks like a legal premise
            feats += [prev_legal * (1 - own_source)[:, None], prev_legal * anaphora[:, None]]
    feats += [own, anaphora[:, None], C.position[:, None]]
    return np.hstack(feats)


def powerset(Fit_X, Y, idx, X_test, min_count=5):
    sets = [tuple(np.flatnonzero(y)) for y in Y[idx]]
    keep = sorted(s for s, n in Counter(sets).items() if n >= min_count)
    target = np.array([keep.index(s) if s in keep else -1 for s in sets])
    ok = target >= 0
    scaler = StandardScaler().fit(Fit_X[idx][ok])
    model = LogisticRegression(C=0.5, max_iter=3000).fit(scaler.transform(Fit_X[idx][ok]), target[ok])
    Q = model.predict_proba(scaler.transform(X_test))
    D = np.zeros((len(X_test), Y.shape[1]), dtype=int)
    for i, c in enumerate(Q.argmax(1)):
        D[i, list(keep[model.classes_[c]])] = 1
    return D, Q.max(1)


def predict_all(C, L1, tfidf="logreg"):
    out = {}
    type_names = [n for n in level1_names(tfidf) if ("type", n, "1") in L1]
    for task in ["type", "scheme"]:
        labels, Y, M = C.task(task)
        names = [n for n in level1_names(tfidf) if (task, n, "1") in L1]
        P = {m: np.zeros((C.n, len(labels))) for m in ["gate", "A", "B", "final"]}
        D = np.zeros((C.n, len(labels)), dtype=int)
        confidence = np.ones(C.n)
        for k in range(1, 6):
            key = str(k)
            X = np.hstack([logit(L1[(task, n, key)]) for n in names] + [C.mark])
            PA = stage(C, X, Y, M, k, fit_lr_stack)
            PL = np.mean([L1[("type", n, key)][:, 1] for n in type_names], axis=0)
            PB = stage(C, context_features(C, PA, PL), Y, M, k, fit_boosting)
            PG = L1[(task, "gate", key)]
            Pf = (PG + PA + PB) / 3  # on training rows these are out-of-fold
            test = np.flatnonzero(M & (C.fold == k))
            train = np.flatnonzero(M & (C.fold != k))
            for m, value in (("gate", PG), ("A", PA), ("B", PB), ("final", Pf)):
                P[m][test] = value[test]
            if task == "type":
                D[test], confidence[test] = powerset(logit(Pf), Y, train, logit(Pf[test]))
            else:
                D[test] = decode(Pf[test])
        out[task] = {"labels": labels, "Y": Y, "M": M, "P": P, "D": D, "confidence": confidence}
    return out


# ---------------------------------------------------------------- metrics and report
def evaluate(Y, D, task):
    labels = LABELS[task]
    f1 = {}
    for j, l in enumerate(labels):
        tp = int(((Y[:, j] == 1) & (D[:, j] == 1)).sum())
        fp = int(((Y[:, j] == 0) & (D[:, j] == 1)).sum())
        fn = int(((Y[:, j] == 1) & (D[:, j] == 0)).sum())
        f1[l] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return {"macro": float(np.nanmean([f1[l] for l in MAIN[task]])),
            "macro_all": float(np.nanmean(list(f1.values()))),
            "exact": float((Y == D).all(axis=1).mean()), "f1": f1}


def bootstrap(Y, Da, Db, files, task, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    docs = np.unique(files)
    rows = {d: np.flatnonzero(files == d) for d in docs}
    dm, de = [], []
    for _ in range(n):
        s = np.concatenate([rows[d] for d in rng.choice(docs, len(docs))])
        a, b = evaluate(Y[s], Da[s], task), evaluate(Y[s], Db[s], task)
        dm.append(a["macro"] - b["macro"])
        de.append(a["exact"] - b["exact"])
    return np.percentile(dm, [2.5, 97.5]), np.percentile(de, [2.5, 97.5])


def table(headers, rows):
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()
    return "\n".join([line(headers), line(["-" * w for w in widths])] + [line(r) for r in rows])


def run_eval(args):
    folder = os.getenv("DEMOSTHENES_DATASET_DIR", str(BASE_DIR / "demosthenes_updated_json"))
    cache = os.getenv("DEMOSTHENES_CACHE_DIR", str(BASE_DIR / ".rag_cache"))
    C = Corpus(folder, cache)
    print("Embedding disponibili: " + ", ".join(EMBEDDINGS[k] for k in C.E), file=sys.stderr)
    print(f"Modello sul TF-IDF: {args.tfidf}", file=sys.stderr)
    if args.output is None:
        suffix = "" if args.tfidf == "logreg" else "_" + args.tfidf
        args.output = BASE_DIR / "results" / f"nollm_predictions{suffix}.jsonl"
    L1 = level1(C, folder, None if args.no_cache else cache, tfidf=args.tfidf)
    out = predict_all(C, L1, args.tfidf)
    sample = {t: {r["file"] + ":" + str(r["id"]) for r in select_targets(C.df, t, set(range(1, 6)), 100, SEED)}
              for t in LABELS}
    rows, per_label = [], []
    for task in ["type", "scheme"]:
        o = out[task]
        Y, M = o["Y"], o["M"]
        gate = decode(o["P"]["gate"])
        for scope in ("tutti", "campione 100"):
            m = M if scope == "tutti" else M & np.isin(C.keys, list(sample[task]))
            for name, D in (("label gate (0.5)", gate), ("nollm", o["D"])):
                r = evaluate(Y[m], D[m], task)
                rows.append([task, scope, name, int(m.sum()), f"{r['macro']:.3f}", f"{r['macro_all']:.3f}",
                             f"{r['exact']:.3f}"])
                if scope == "tutti":
                    per_label.append([task, name] + [f"{r['f1'][l]:.2f}" for l in LABELS["scheme"]] if task == "scheme"
                                     else [task, name, f"{r['f1']['F']:.2f}", f"{r['f1']['L']:.2f}"])
        cm, ce = bootstrap(Y[M], o["D"][M], gate[M], C.file[M], task, n=args.bootstrap)
        rows.append([task, "tutti", f"nollm - gate (IC95 per documento)", "", f"[{cm[0]:+.3f}, {cm[1]:+.3f}]", "",
                     f"[{ce[0]:+.3f}, {ce[1]:+.3f}]"])
    print(table(["task", "passaggi", "modello", "n", "macroF1", "macroF1 +Princ", "esatte"], rows))
    print("\nF1 per etichetta (tutti i passaggi):")
    print(table(["task", "modello", "F/Aut", "L/Class", "Itpr", "Prec", "Princ", "Rule"],
                [r + [""] * (8 - len(r)) for r in per_label]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for task in ["type", "scheme"]:
                o = out[task]
                for i in np.flatnonzero(o["M"]):
                    handle.write(json.dumps({
                        "task": task, "key": C.keys[i], "fold": int(C.fold[i]),
                        "gold": [l for j, l in enumerate(o["labels"]) if o["Y"][i, j]],
                        "labels": [l for j, l in enumerate(o["labels"]) if o["D"][i, j]],
                        "probabilities": {l: round(float(o["P"]["final"][i, j]), 4) for j, l in enumerate(o["labels"])},
                        "gate_probabilities": {l: round(float(o["P"]["gate"][i, j]), 4) for j, l in enumerate(o["labels"])},
                        "confidence": round(float(o["confidence"][i]), 4),
                        "tfidf_model": args.tfidf,
                    }, ensure_ascii=False) + "\n")
        print(f"\nPredizioni salvate in {args.output}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classificatore type/scheme senza LLM (label gate + stack + contesto)")
    commands = parser.add_subparsers(dest="command", required=True)
    ev = commands.add_parser("eval", help="Valutazione annidata su tutti i fold")
    ev.add_argument("--tfidf", choices=list(TFIDF_CHOICES), default="logreg",
                    help="Modello sul TF-IDF: logreg (regressione logistica, default), svc (LinearSVC) o both")
    ev.add_argument("--output", type=Path, default=None,
                    help="Default: results/nollm_predictions.jsonl (logreg), nollm_predictions_svc.jsonl, "
                         "nollm_predictions_both.jsonl")
    ev.add_argument("--bootstrap", type=int, default=2000, help="Repliche bootstrap per documento (default 2000)")
    ev.add_argument("--no-cache", action="store_true", help="Ricalcola le predizioni di primo livello")
    args = parser.parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
