# Strategie di selezione per riduzione chiamate e costo chiamate ed esempi in base ad accordo vicini (primi) e skip LLM se vicini unanimi e affidabili sul training set
import math

from rag_mod.rag_few_shot import FewShotRetriever, json_bytes, normalized


STRATEGIES = ("hybrid", "adaptive", "cascade")
DEFAULT_MARKER_BIAS = 0.7
SINGLE_PASS = ("adaptive", "cascade")


# Limite inferiore al 95% (margine per capire se label è affidabile sul training set)
def precision_lower_bound(correct, cases, z=1.645):
    if not cases:
        return 0.0
    p = correct / cases
    centre = p + z * z / (2 * cases)
    spread = z * math.sqrt(p * (1 - p) / cases + z * z / (4 * cases * cases))
    return (centre - spread) / (1 + z * z / cases)


# Strategia con meno esempi se i primi sono d'accordo, altrimenti più esempi
class AdaptiveRetriever(FewShotRetriever):
    strategy = "adaptive"

    def __init__(self, df, *args, min_examples=3, pool_size=15,
                 agreement_window=None, **kwargs):
        if min_examples < 1 or not 2 <= pool_size <= 25:
            raise ValueError("min_examples >= 1 e pool_size tra 2 e 15.")
        self.min_examples = min_examples
        self.pool_size = pool_size
        self.agreement_window = agreement_window
        super().__init__(df, *args, **kwargs)

    # Primi candidati in ordine di ranking
    def _pool(self, candidates, size):
        pool, seen_texts = [], set()
        for i in candidates:
            if self._norm[i] not in seen_texts:
                seen_texts.add(self._norm[i])
                pool.append(i)
                if len(pool) == size:
                    break
        return pool

    def _select_adaptive(self, task, candidates, fused, top_k, budget):
        pool = self._pool(candidates, self.pool_size)
        labels = self._labels[task]
        rank = {i: position for position, i in enumerate(pool)}
        examples, picked, done = [], [], set()

        def fill(limit, new_label_only=False):
            for i in pool:
                if len(picked) >= limit:
                    return
                if i in done:
                    continue
                if new_label_only and not (
                        labels[i] - set().union(*(labels[j] for j in picked))):
                    continue
                if any(self._overlap(i, j) >= 0.9 for j in picked):
                    done.add(i)
                    continue
                example = self._example(i, task, fused[i])
                done.add(i)
                if json_bytes(examples + [example]) <= budget:
                    examples.append(example)
                    picked.append(i)

        k_min = min(self.min_examples, top_k)
        fill(k_min)
        window = top_k if self.agreement_window is None else self.agreement_window
        neighbourhood = picked + [i for i in pool if i not in done][
            :max(0, window - len(picked))]
        agreement = len({labels[i] for i in neighbourhood}) <= 1
        if not agreement and len(picked) < top_k:
            # Riserva fino a 2 slot per etichette non ancora presenti
            reserved = min(2, top_k - len(picked))
            fill(top_k - reserved)
            fill(top_k, new_label_only=True)
            fill(top_k)
        order = sorted(range(len(picked)), key=lambda n: rank[picked[n]])
        examples = [examples[n] for n in order]
        info = {"candidates": len(pool),
                "adaptive": {"min": k_min, "max": top_k, "agreement": agreement}}
        return examples, info

    def _select(self, query, task, candidates, fused, top_k, budget):
        examples, info = self._select_adaptive(task, candidates, fused, top_k, budget)
        return examples, info, None


# gate basato sull'affidabilità sul training set (skip LLM)
class CascadeRetriever(AdaptiveRetriever):
    strategy = "cascade"

    def __init__(self, df, *args, gate_neighbours=3, gate_precision=0.92,
                 gate_support=10, **kwargs):
        if gate_neighbours < 2 or not 0.5 <= gate_precision <= 1 or gate_support < 1:
            raise ValueError("gate_neighbours >= 2, gate_precision tra 0.5 e 1, "
                             "gate_support >= 1.")
        self.gate_neighbours = gate_neighbours
        self.gate_precision = gate_precision
        self.gate_support = gate_support
        self._reliability = {}
        super().__init__(df, *args, **kwargs)

    # Etichetta condivisa dai vicini più prossimi, oppure None
    def _unanimous(self, task, candidates):
        nearest = self._pool(candidates, self.gate_neighbours)
        if len(nearest) < self.gate_neighbours:
            return None
        answers = {self._labels[task][i] for i in nearest}
        return next(iter(answers)) if len(answers) == 1 else None

    # {answer: (cases, correct)} sul solo pool di training
    def gate_reliability(self, task):
        if task not in self._reliability:
            counts = {}
            for i in map(int, self._task_mask[task].nonzero()[0]):
                row = self.rows[i]
                eligible = self._eligible(task, self._norm[i], normalized(row["file"]), None)
                vector = None if self.embeddings is None else self.embeddings[i]
                candidates = self._candidates(row["text"], eligible, vector, task)[0]
                answer = self._unanimous(task, candidates)
                if answer is not None:
                    cases, correct = counts.get(answer, (0, 0))
                    counts[answer] = (cases + 1, correct + (answer == self._labels[task][i]))
            self._reliability[task] = counts
        return self._reliability[task]

    def _gate(self, task, answer):
        if answer is None:
            return {"decided": False, "reason": "vicini non unanimi"}
        cases, correct = self.gate_reliability(task).get(answer, (0, 0))
        bound = precision_lower_bound(correct, cases)
        gate = {"decided": False, "labels": sorted(answer),
                "neighbours": self.gate_neighbours, "support": cases,
                "training_precision": round(correct / cases, 4) if cases else None,
                "precision_lower_bound": round(bound, 4),
                "required_precision": self.gate_precision}
        if cases < self.gate_support or bound < self.gate_precision:
            gate["reason"] = "risposta non abbastanza affidabile sul training set"
        else:
            gate["decided"] = True
        return gate

    def _select(self, query, task, candidates, fused, top_k, budget):
        examples, info, warning = super()._select(
            query, task, candidates, fused, top_k, budget)
        info["_unanimous"] = self._unanimous(task, candidates)
        return examples, info, warning

    def retrieve(self, query, task="element", target_text="", exclude_doc_id="",
                 top_k=5, max_context_bytes=12000, exclude_example_ids=None):
        result = super().retrieve(query, task, target_text, exclude_doc_id, top_k,
                                  max_context_bytes, exclude_example_ids)
        answer = result.pop("_unanimous")
        # Il gate decide solo sulla query originale e senza esempi già esclusi
        own_query = normalized(query) == normalized(target_text or query)
        if own_query and not exclude_example_ids:
            result["gate"] = self._gate(task, answer)
        else:
            result["gate"] = {"decided": False, "reason": "ricerca non sul passaggio originale"}
        return result


# retriever per la strategia richiesta
def make_retriever(df, *args, strategy="hybrid", min_examples=3, pool_size=15,
                   agreement_window=None, gate_neighbours=3, gate_precision=0.92,
                   gate_support=10, marker_bias=None, **kwargs):
    if strategy not in STRATEGIES:
        raise ValueError("strategy deve essere hybrid, adaptive oppure cascade.")
    if marker_bias is None:
        marker_bias = DEFAULT_MARKER_BIAS if strategy == "cascade" else 0.0
    kwargs["marker_bias"] = marker_bias
    if strategy == "hybrid":
        return FewShotRetriever(df, *args, **kwargs)
    adaptive = {"min_examples": min_examples, "pool_size": pool_size,
                "agreement_window": agreement_window}
    if strategy == "adaptive":
        return AdaptiveRetriever(df, *args, **adaptive, **kwargs)
    return CascadeRetriever(df, *args, **adaptive, gate_neighbours=gate_neighbours,
                            gate_precision=gate_precision, gate_support=gate_support,
                            **kwargs)
