# motore di ricerca base che pesca gli esempi migliori dal set di addestramento, tenendo fuori i dati di test, quelli troppo simili e con il limite di byte.
import json
import math
import re
import time
from collections import Counter

import numpy as np

from rag_mod.rag_markers import SCHEME_MARKERS_V2, TYPE_MARKERS, MarkerIndex


TASK_COLUMNS = {"element": "element", "type": "type", "scheme": "schemes"}


def normalized(text):
    return " ".join(str(text).casefold().split())


def tokens(text):
    # Mantiene negazioni e riferimenti normativi
    return re.findall(r"\w+", str(text).casefold())


def json_bytes(value):
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


class FewShotRetriever:
    strategy = "hybrid"

    def __init__(self, df, model=None, embeddings=None, semantic_enabled=False,
                 holdout_fold=5, max_examples=5, max_context_bytes=12000,
                 query_cache=None, marker_bias=0.0, type_markers=False,
                 min_label_support=0):
        if holdout_fold not in range(1, 6):
            raise ValueError("holdout_fold deve essere tra 1 e 5.")
        if max_examples < 1 or max_context_bytes < 512:
            raise ValueError("Budget RAG non valido.")
        if not 0 <= marker_bias <= 5:
            raise ValueError("marker_bias deve essere tra 0 e 5.")
        if min_label_support < 0:
            raise ValueError("min_label_support non può essere negativo.")
        self.marker_bias = float(marker_bias)
        self.min_label_support = int(min_label_support)
        self.holdout_fold = holdout_fold
        self.max_examples = min(max_examples, 10)
        self.max_context_bytes = min(max_context_bytes, 48000)
        mask = df["split"].isin(set(range(1, 6)) - {holdout_fold})
        mask &= df["element"].isin(["prem", "conc"])
        mask &= df["text"].fillna("").str.strip().ne("")
        indices = np.flatnonzero(mask.to_numpy())
        self.rows = df.iloc[indices].to_dict(orient="records")
        self.model = model
        self.embeddings = None
        self._query_vectors = {} if query_cache is None else query_cache
        if semantic_enabled and len(indices):
            emb = np.asarray(embeddings, dtype=np.float32)
            if emb.ndim != 2 or len(emb) != len(df) or not np.isfinite(emb).all():
                raise ValueError("Indice embedding non coerente con il dataset.")
            selected = emb[indices]
            self.embeddings = selected / np.maximum(
                np.linalg.norm(selected, axis=1, keepdims=True), 1e-12)
        self._build_filters()
        self._build_lexical_index()
        self._markers = {}
        if self.marker_bias:
            texts = [r["text"] for r in self.rows]
            tables = {"scheme": SCHEME_MARKERS_V2, **({"type": TYPE_MARKERS} if type_markers else {})}
            self._markers = {task: MarkerIndex(table, texts) for task, table in tables.items()}

    # Chiavi ed etichette precalcolate per riga
    def _build_filters(self):
        rows = self.rows
        self._ids = [r["file"] + ":" + str(r["id"]) for r in rows]
        self._id_rows = {}
        for i, key in enumerate(self._ids):
            self._id_rows.setdefault(key, []).append(i)
        self._norm = [normalized(r["text"]) for r in rows]
        codes = {name: code for code, name in enumerate(sorted({r["file"] for r in rows}))}
        self._file_code = np.array([codes[r["file"]] for r in rows], dtype=np.int64)
        self._text_files, self._alias_files = {}, {}
        for i, row in enumerate(rows):
            code = codes[row["file"]]
            self._text_files.setdefault(self._norm[i], set()).add(code)
            for alias in (row["doc_id"], row["document_name"], row["file"],
                          row["file"].rsplit(".", 1)[0]):
                self._alias_files.setdefault(normalized(alias), set()).add(code)
        self._labels, self._task_mask = {}, {}
        self._label_names, self._label_matrix = {}, {}
        for task, column in TASK_COLUMNS.items():
            labels = []
            for row in rows:
                value = row[column]
                labels.append(frozenset(([value] if task == "element" else value)
                                        if value else ()))
            names = sorted(set().union(*labels)) if labels else []
            position = {name: j for j, name in enumerate(names)}
            matrix = np.zeros((len(rows), len(names)), dtype=bool)
            for i, row_labels in enumerate(labels):
                for name in row_labels:
                    matrix[i, position[name]] = True
            self._labels[task] = labels
            self._task_mask[task] = np.array([bool(x) for x in labels], dtype=bool)
            self._label_names[task] = names
            self._label_matrix[task] = matrix

    # Indice BM25 (k1=1.5, b=0.75) 
    def _build_lexical_index(self):
        counts = [Counter(tokens(r["text"])) for r in self.rows]
        self._token_sets = [frozenset(c) for c in counts]
        lengths = np.array([sum(c.values()) for c in counts])
        average = float(lengths.mean()) if len(self.rows) else 1.0
        postings = {}
        for i, row_counts in enumerate(counts):
            for term, frequency in row_counts.items():
                postings.setdefault(term, []).append((i, frequency))
        self._postings = {}
        for term, posting in postings.items():
            rows = np.array([i for i, _ in posting], dtype=np.int64)
            freq = np.array([f for _, f in posting], dtype=np.int64)
            idf = math.log(1 + (len(self.rows) - len(posting) + 0.5) /
                           (len(posting) + 0.5))
            norm = 1.5 * (0.25 + 0.75 * lengths[rows] / max(average, 1))
            self._postings[term] = (rows, idf * freq * 2.5 / (freq + norm))

    def _lexical_scores(self, query):
        scores = np.zeros(len(self.rows))
        for term in sorted(set(tokens(query))):
            posting = self._postings.get(term)
            if posting is not None:
                scores[posting[0]] += posting[1]
        return scores

    def _eligible(self, task, target, excluded, exclude_example_ids):
        mask = self._task_mask[task].copy()
        # Esclude l'intero documento sorgente se il target coincide con un passaggio
        files = set(self._text_files.get(target, ()))
        if excluded:
            files |= self._alias_files.get(excluded, set())
        if files:
            mask &= ~np.isin(self._file_code, sorted(files))
        for key in exclude_example_ids or []:
            for i in self._id_rows.get(key, ()):
                mask[i] = False
        return np.flatnonzero(mask)

    def _query_vector(self, query):
        vector = self._query_vectors.get(query)
        if vector is None:
            q = np.asarray(self.model.encode([query]), dtype=np.float32)[0]
            if not np.isfinite(q).all() or np.linalg.norm(q) == 0:
                raise ValueError("Embedding query nullo o non finito.")
            vector = q / np.linalg.norm(q)
            if len(self._query_vectors) >= 8192:
                self._query_vectors.clear()
            self._query_vectors[query] = vector
        return vector

    @staticmethod
    def _ranking(eligible, scores):
        hits = eligible[scores[eligible] > 0]
        return hits[np.lexsort((hits, -scores[hits]))][:50].tolist()

    # Fusione 
    def _candidates(self, query, eligible, vector=None, task=None, target=None):
        rankings = [self._ranking(eligible, self._lexical_scores(query))]
        backend, warning = "bm25", None
        if self.embeddings is not None and len(eligible):
            try:
                dense = self.embeddings @ (self._query_vector(query) if vector is None
                                           else vector)
                rankings.append(self._ranking(eligible, dense))
                backend = "bm25+dense_rrf"
            except Exception as exc:
                warning = "Ricerca semantica non disponibile: " + type(exc).__name__
        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        markers = self._markers.get(task)
        if markers is not None and fused:
            rows = list(fused)
            overlap = markers.overlap(markers.signature(target or query), rows)
            for i, score in zip(rows, overlap.tolist()):
                fused[i] *= 1 + self.marker_bias * score
        candidates = sorted(fused, key=lambda i: (-fused[i], i))[:25]
        return candidates, fused, backend, warning

    def _marker_report(self, task, target):
        markers = self._markers.get(task)
        if markers is None:
            return {}
        return {"markers": {"bias": self.marker_bias,
                            "target": markers.names(markers.signature(target))}}

    def _example(self, i, task, score):
        row = self.rows[i]
        output = row[TASK_COLUMNS[task]]
        if task != "element":
            output = sorted(set(output))
        return {
            "example_id": self._ids[i],
            "doc_id": row["doc_id"], "file": row["file"],
            "split": int(row["split"]), "input": row["text"],
            "output": output, "score": round(score, 6),
        }

    def _overlap(self, i, j):
        a, b = self._token_sets[i], self._token_sets[j]
        return len(a & b) / max(len(a | b), 1)

    # Selezione ibrida con penalità per ridondanza
    def _select_diverse(self, task, candidates, fused, top_k, budget):
        candidates = list(candidates)
        examples, seen_texts, selected = [], set(), []
        while candidates and len(examples) < top_k:
            def utility(i):
                redundancy = max((self._overlap(i, j) for j in selected), default=0.0)
                return fused[i] * (1 - 0.5 * redundancy)
            i = max(candidates, key=utility)
            candidates.remove(i)
            if self._norm[i] in seen_texts:
                continue
            example = self._example(i, task, fused[i])
            if json_bytes(examples + [example]) > budget:
                continue
            examples.append(example)
            selected.append(i)
            seen_texts.add(self._norm[i])
        return examples

    def _select(self, query, task, candidates, fused, top_k, budget):
        return self._select_diverse(task, candidates, fused, top_k, budget), {}, None

    def retrieve(self, query, task="element", target_text="", exclude_doc_id="",
                 top_k=5, max_context_bytes=12000, exclude_example_ids=None):
        started = time.perf_counter()
        if task not in TASK_COLUMNS:
            raise ValueError("task deve essere element, type oppure scheme.")
        query = str(query).strip()
        if not query or len(query) > 50000:
            raise ValueError("query vuota o superiore a 50000 caratteri.")
        if top_k < 1 or max_context_bytes < 512:
            raise ValueError("top_k deve essere positivo e il budget almeno 512 byte.")
        top_k = min(int(top_k), self.max_examples)
        budget = min(int(max_context_bytes), self.max_context_bytes)
        eligible = self._eligible(task, normalized(target_text or query),
                                  normalized(exclude_doc_id), exclude_example_ids)
        candidates, fused, backend, warning = self._candidates(
            query, eligible, task=task, target=target_text or query)
        examples, extra, selection_warning = self._select(
            query, task, candidates, fused, top_k, budget)
        warning = "; ".join(w for w in (warning, selection_warning) if w) or None
        counts = self._label_matrix[task][eligible].sum(axis=0)
        min_support = max(1, self.min_label_support)
        labels = [name for name, n in zip(self._label_names[task], counts) if n >= min_support]
        if self.min_label_support and task != "element":
            allowed_set = set(labels)
            for example in examples:
                filtered = [x for x in example["output"] if x in allowed_set]
                if not filtered and "Itpr" in allowed_set:
                    filtered = ["Itpr"]
                example["output"] = filtered or example["output"]
        return {
            "ok": True, "task": task, "backend": backend,
            "holdout_fold": self.holdout_fold, "count": len(examples),
            "allowed_labels": labels, "examples": examples,
            "context_bytes": json_bytes(examples), "max_context_bytes": budget,
            "warning": warning,
            "message": "" if examples else "Nessun esempio pertinente entro i filtri e il budget.",
            "strategy": self.strategy, **extra, **self._marker_report(task, target_text or query),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
