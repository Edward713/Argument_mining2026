# Gate per etichetta (type/scheme): estende il gate del cascade dalla risposta intera alla singola etichetta.
# Per ogni etichetta stima una probabilità combinando voti dei vicini, marcatori testuali, embedding legal-bert
# e (solo type) il contesto del documento; blocca le etichette affidabili sul training (limite di Wilson,
# come il gate) e lascia all'LLM solo quelle incerte.
import re

import numpy as np

from rag_mod.rag_few_shot import normalized
from rag_mod.rag_markers import SCHEME_MARKERS_V2, TYPE_MARKERS


LABEL_GATE_TASKS = ("type", "scheme")
CONTEXT_TASKS = ("type",)
_HYPHENS = re.compile("[‐-―]")

# Marcatori: citazioni di norme/precedenti/AG (scheme) e riferimenti al caso concreto (fatti, type)
LABEL_GATE_MARKERS = {
    "article": (r"\bArticles? \d+", 0),
    "treaty_reg": (r"\bTFEU\b|\bTreat(?:y|ies)\b|\bRegulation\b|\bDirective\b|\bStatute\b"
                   r"|\b(?:EC|CS|EEC)\b", re.I),
    "case_cite": (r"\b(?:Case|Joined Cases)\s+[CT]-?\s?\d+/\d+|\b[CT]-\d+/\d+|EU:[CT]:\d{4}|\bECR\b", re.I),
    "judgment_of": (r"\bjudgments? of \d{1,2} \w+ \d{4}|\border of \d{1,2} \w+ \d{4}", re.I),
    "caselaw": (r"case-law|case law|settled|consistent(?:ly)?|the Court has (?:held|ruled|stated)", re.I),
    "that_judgment": (r"in that judgment|that case-law|in that case|the Court held"
                      r"|the Court (?:has )?(?:stated|observed|found)", re.I),
    "advocate_general": (r"Advocate General", re.I),
    "paragraph": (r"paragraphs? \d+", re.I),
    "it_follows": (r"\bIt follows\b|\bconsequently\b|\btherefore\b|\bThus\b|\bhence\b", re.I),
    "concept": (r"concept of|within the meaning of|meaning of"
                r"|must be (?:interpreted|understood|construed)|interpret", re.I),
    "condition": (r"condition|criteri|requirement|necessary|must be (?:satisfied|met|fulfilled)"
                  r"|first,|second,", re.I),
    "principle": (r"principle", re.I),
    "named_principle": (r"legal certainty|legitimate expectation|equal treatment|proportionality"
                        r"|sound administration|rule of law", re.I),
    "purpose": (r"purpose|objective|aim of|effectiveness|effet utile|intention", re.I),
    "present_judgment": (r"of the present judgment|paragraphs? \d+ (?:to \d+ )?above|\babove\b", re.I),
    "case_at_issue": (r"judgment under appeal|decision at issue|contested decision|measure at issue"
                      r"|the appellant|the applicant|present case", re.I),
    "general_court": (r"General Court|Court of First Instance", re.I),
    "general_court_did": (r"(?:General Court|Court of First Instance)\s+(?:held|found|stated|considered"
                          r"|concluded|noted|observed|emphasised|rejected|erred|did not|was|correctly"
                          r"|rightly)", re.I),
    "party_submits": (r"submits|contends|claims|argues|maintains|alleg", re.I),
    "unfounded": (r"unfounded|must be rejected|must be dismissed|ineffective|inadmissible", re.I),
    "modal": (r"\bmust\b|\bshall\b|\bmay not\b|it is necessary|is required", re.I),
    "national": (r"Spanish|Italian|German|French|Netherlands|national law|Member State", re.I),
}
_PATTERNS = [re.compile(p, f) for p, f in LABEL_GATE_MARKERS.values()]
# Anche le categorie di marcatori già usate dal retriever (rag_markers.py)
_PATTERNS += [re.compile("|".join("(?:%s)" % x for x in table[c][1]), re.I)
              for table in (TYPE_MARKERS, SCHEME_MARKERS_V2) for c in table]


def marker_vector(text):
    text = _HYPHENS.sub("-", str(text))
    return np.array([bool(p.search(text)) for p in _PATTERNS], dtype=float)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# Regressione logistica L2 (Newton-IRLS) senza dipendenze: intercetta non penalizzata
def fit_logistic(X, y, l2=1.0, iterations=60):
    X1 = np.hstack([X, np.ones((len(X), 1))])
    penalty = np.full(X1.shape[1], float(l2))
    penalty[-1] = 1e-8
    w = np.zeros(X1.shape[1])
    for _ in range(iterations):
        p = _sigmoid(X1 @ w)
        gradient = X1.T @ (p - y) + penalty * w
        hessian = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict_logistic(w, X):
    return _sigmoid(X @ w[:-1] + w[-1])


# Limite inferiore al 95% (Wilson), come nel gate del cascade
def precision_lower_bound(correct, cases, z=1.645):
    if not cases:
        return 0.0
    p = correct / cases
    centre = p + z * z / (2 * cases)
    spread = z * np.sqrt(p * (1 - p) / cases + z * z / (4 * cases * cases))
    return float((centre - spread) / (1 + z * z / cases))


# Ordine delle frasi argomentative per documento: chiave (file, testo) -> vicini e posizione
def document_order(df):
    order, keys = {}, {}
    mask = df["element"].isin(["prem", "conc"]) & df["text"].fillna("").str.strip().ne("")
    rows = df[mask]
    rows = rows.assign(_start=rows["start"].astype(float)).sort_values(["file", "_start"])
    aliases = {}
    for file, group in rows.groupby("file", sort=False):
        texts, elements = group["text"].tolist(), group["element"].tolist()
        items = [(file, normalized(t)) for t in texts]
        for n, item in enumerate(items):
            order[item] = {
                "prev": (items[n - 1], texts[n - 1], elements[n - 1]) if n else None,
                "next": ((items[n + 1], texts[n + 1], elements[n + 1])
                         if n + 1 < len(items) else None),
                "position": n / max(len(items) - 1, 1)}
        for alias in (file, file.rsplit(".", 1)[0], group["doc_id"].iloc[0],
                      group["document_name"].iloc[0]):
            aliases[normalized(alias)] = file
    keys["aliases"] = aliases
    return order, keys


class LabelGate:
    def __init__(self, retriever, task, precision=0.9, reliable_f1=0.85, min_support=15,
                 max_leak=0.05, order=None, aliases=None, use_markers=True):
        if task not in LABEL_GATE_TASKS:
            raise ValueError("Il gate per etichetta supporta solo type e scheme.")
        self.retriever = retriever
        self.task = task
        self.precision = precision
        self.reliable_f1 = reliable_f1
        self.min_support = min_support
        self.max_leak = max_leak
        self.use_markers = use_markers
        counts = retriever._label_matrix[task].sum(axis=0)
        min_sup = max(1, getattr(retriever, "min_label_support", 0))
        self.names = [n for n, c in zip(retriever._label_names[task], counts) if c >= min_sup]
        self.order = order if task in CONTEXT_TASKS else None
        self.aliases = aliases or {}
        self._fit()

    # Frazioni di vicini con ciascuna etichetta (primi 3, 5, 10) e unanimità dei primi 3
    def _knn(self, text, file, vector=None):
        r = self.retriever
        eligible = r._eligible(self.task, normalized(text), normalized(file), None)
        candidates = r._candidates(text, eligible, vector, self.task, text)[0]
        pool = r._pool(candidates, 10)
        labels = r._labels[self.task]
        features = []
        for k in (3, 5, 10):
            nearest = pool[:k]
            if not nearest:
                features += [0.0] * len(self.names)
            else:
                features += [np.mean([n in labels[j] for j in nearest]) for n in self.names]
        features.append(float(len({labels[j] for j in pool[:3]}) == 1) if pool else 0.0)
        return features

    def _base(self, text, file, vector=None):
        knn = self._knn(text, file, vector)
        if not self.use_markers:
            return np.array(knn, dtype=float)
        return np.array(knn + list(marker_vector(text)))

    # Probabilità out-of-fold (raggruppate per fold di training) e modello finale per ogni etichetta
    def _stack(self, X, Y, groups, l2):
        oof = np.zeros(Y.shape)
        models = []
        prior = Y.mean(axis=0)
        for j in range(Y.shape[1]):
            if Y[:, j].sum() < 3 or Y[:, j].sum() > len(Y) - 3:
                oof[:, j] = prior[j]
                models.append(None)
                continue
            for g in np.unique(groups):
                train, test = groups != g, groups == g
                if 0 < Y[train, j].sum() < train.sum():
                    oof[test, j] = predict_logistic(fit_logistic(X[train], Y[train, j], l2), X[test])
                else:
                    oof[test, j] = Y[train, j].mean()
            models.append(fit_logistic(X, Y[:, j], l2))
        return oof, models, prior

    @staticmethod
    def _apply(models, prior, X):
        return np.column_stack([predict_logistic(m, X) if m is not None else np.full(len(X), p)
                                for m, p in zip(models, prior)])

    def _context(self, item, probabilities):
        info = self.order.get(item) if self.order else None
        size = len(self.names)
        features = []
        for side in ("prev", "next"):
            neighbour = info and info[side]
            if neighbour and neighbour[2] == "prem" and neighbour[0] in probabilities:
                features += list(probabilities[neighbour[0]]) + [1.0]
            else:
                features += [0.0] * size + [0.0]
        features += [float(bool(info and info[s] and info[s][2] == "conc")) for s in ("prev", "next")]
        position = info["position"] if info else 0.5
        return features + [position, position * position]

    def _fit(self):
        r = self.retriever
        rows = [int(i) for i in np.flatnonzero(r._task_mask[self.task])]
        Y = np.array([[n in r._labels[self.task][i] for n in self.names] for i in rows], dtype=float)
        groups = np.array([int(r.rows[i]["split"]) for i in rows])
        vectors = r.embeddings
        X = np.array([self._base(r.rows[i]["text"], r.rows[i]["file"],
                                 None if vectors is None else vectors[i]) for i in rows])
        self._probe = None
        if vectors is not None:
            # Sonda lineare sugli embedding (out-of-fold per non gonfiare il secondo livello)
            probe_oof, probe_models, probe_prior = self._stack(vectors[rows], Y, groups, l2=0.5)
            self._probe = (probe_models, probe_prior)
            X = np.hstack([X, probe_oof])
        level1_oof, self._level1, self._prior = self._stack(X, Y, groups, l2=1.0)
        # Soglie separate: con contesto (livello 2) e senza (livello 1, es. testo libero)
        self._calibration = {False: self._calibrate(level1_oof, Y)}
        self._level2 = None
        if self.order is not None:
            items = [(r.rows[i]["file"], r._norm[i]) for i in rows]
            known = dict(zip(items, level1_oof))
            C = np.array([self._context(item, known) for item in items])
            level2_oof, self._level2, _ = self._stack(np.hstack([X, C]), Y, groups, l2=1.0)
            self._calibration[True] = self._calibrate(level2_oof, Y)
        self.thresholds, self.training_f1, self.reliable = self._calibration[self._level2 is not None]

    # Etichette affidabili (F1 out-of-fold) e soglie con limite di Wilson >= precision.
    # max_leak: una soglia "presente" può includere al massimo questa quota dei negativi veri,
    # una soglia "assente" al massimo questa quota dei positivi veri (evita blocchi banali
    # sulle etichette molto frequenti o molto rare)
    def _calibrate(self, P, Y):
        thresholds, training_f1 = {}, {}
        for j, name in enumerate(self.names):
            p, y = P[:, j], Y[:, j].astype(bool)
            predicted = p >= 0.5
            tp = int((predicted & y).sum())
            denominator = 2 * tp + int((predicted & ~y).sum()) + int((~predicted & y).sum())
            training_f1[name] = 2 * tp / denominator if denominator else 0.0
            high = low = None
            negatives, positives = max(int((~y).sum()), 1), max(int(y.sum()), 1)
            for t in np.arange(0.50, 0.995, 0.01):
                m = p >= t
                if (m.sum() >= self.min_support and
                        (m & ~y).sum() <= self.max_leak * negatives and
                        precision_lower_bound(int(y[m].sum()), int(m.sum())) >= self.precision):
                    high = round(float(t), 2)
                    break
            for t in np.arange(0.50, 0.005, -0.01):
                m = p <= t
                if (m.sum() >= self.min_support and
                        (m & y).sum() <= self.max_leak * positives and
                        precision_lower_bound(int((~y[m]).sum()), int(m.sum())) >= self.precision):
                    low = round(float(t), 2)
                    break
            thresholds[name] = (high, low)
        return thresholds, training_f1, {n for n, f in training_f1.items() if f >= self.reliable_f1}

    def _level1_probabilities(self, text, file):
        r = self.retriever
        vector = r._query_vector(text) if self._probe is not None else None
        X = self._base(text, file, vector)[None, :]
        if self._probe is not None:
            X = np.hstack([X, self._apply(*self._probe, vector[None, :])])
        return X, self._apply(self._level1, self._prior, X)[0]

    def probabilities(self, text, file=""):
        X, level1 = self._level1_probabilities(text, file)
        item = (self.aliases.get(normalized(file)), normalized(text))
        if self._level2 is None or item not in self.order:
            return level1, False
        known = {item: level1}
        for side in ("prev", "next"):
            neighbour = self.order[item][side]
            if neighbour and neighbour[2] == "prem":
                known[neighbour[0]] = self._level1_probabilities(neighbour[1], file)[1]
        C = np.array([self._context(item, known)])
        return self._apply(self._level2, self._prior, np.hstack([X, C]))[0], True

    # Etichette bloccate (presenti/assenti), incerte e risposta di riserva
    def decide(self, text, file=""):
        p, used_context = self.probabilities(text, file)
        thresholds, _, reliable = self._calibration[used_context]
        present, absent, undecided = [], [], []
        for name, q in zip(self.names, p):
            high, low = thresholds[name]
            if name in reliable and high is not None and q >= high:
                present.append(name)
            elif name in reliable and low is not None and q <= low:
                absent.append(name)
            else:
                undecided.append(name)
        fallback = [n for n, q in zip(self.names, p) if q >= 0.5] or [self.names[int(np.argmax(p))]]
        return {"present": present, "absent": absent, "undecided": undecided,
                "decided": not undecided and bool(present), "fallback": fallback,
                "probabilities": {n: round(float(q), 4) for n, q in zip(self.names, p)},
                "reliable": sorted(reliable), "context": used_context,
                "required_precision": self.precision}
