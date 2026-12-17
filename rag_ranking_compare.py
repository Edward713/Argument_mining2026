# Confronta le tecniche di retrieval senza modello (proxy: bm25, legalbert, bm25_legalbert, bm25_legalbert_markers),
# esegue con Gemini la configurazione finale e quella con i testi degli esempi (llm) e ne riassume i risultati (report).
import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rag_compare import (
    BASE_DIR,
    CONTEXT_BYTES,
    MAX_EXAMPLES,
    MIN_EXAMPLES,
    SEED,
    _enrich_errors,
    _format_error_trace,
    compact_retrieved,
    gold_coverage,
    gold_labels,
    load_corpus,
    macro_f1,
    weighted_f1,
    read_records,
    select_targets,
    table,
    vote,
)
from rag_config import load_env
from rag_mod.rag_classifier import (
    _item_outcome,
    _prepare_item,
    classify_batch_with_rag,
    local_retrieve,
    prior_filter,
    render_demonstrations,
)
from rag_mod.rag_few_shot import FewShotRetriever, TASK_COLUMNS, json_bytes
from rag_mod.rag_smart import CascadeRetriever, DEFAULT_MARKER_BIAS, STRATEGIES


# Modalità usate nella tesi. Le prime quattro servono al confronto offline tra tecniche di retrieval (proxy).
# bm25_legalbert_best_v3 è il retriever (fusione con marcatori, gate per passaggio) su cui si appoggiano le due
# modalità con LLM: la configurazione finale (_rescue) e quella con i testi degli esempi (_demos).
RANKING_MODES = (
    "bm25",
    "legalbert",
    "bm25_legalbert",
    "bm25_legalbert_markers",
    "bm25_legalbert_best_v3",
    "bm25_legalbert_best_v3_votes_en_ci_rescue",
    "bm25_legalbert_best_v3_votes_en_ci_rescue_demos",
)
# Modalità con LLM: più passaggi della stessa sentenza per chiamata (istruzioni e codebook inviati una volta);
# ogni passaggio riceve le etichette degli esempi recuperati e, con _demos, anche i loro testi.
BATCH_MODES = (
    "bm25_legalbert_best_v3_votes_en_ci_rescue",
    "bm25_legalbert_best_v3_votes_en_ci_rescue_demos",
)
# Prompt in inglese, definizioni Itpr/Class riscritte, recupero di Itpr e filtro su Class: comuni alle due modalità
EN_MODES = CI_MODES = RESCUE_MODES = CLASS_FILTER_MODES = BATCH_MODES
DEMO_MODES = ("bm25_legalbert_best_v3_votes_en_ci_rescue_demos",)
# Le modalità con LLM riusano il retriever di best_v3
RETRIEVAL_MODE = {mode: "bm25_legalbert_best_v3" for mode in BATCH_MODES}
CASCADE_MODES = ("bm25_legalbert_best_v3", *BATCH_MODES)
CODEBOOK_MODES = LABEL_GATE_REMOVED = PROMPT_V2_MODES = V3_MODES = ADAPTIVE_MODES = CASCADE_MODES
LABEL_GATE_MODES = ()
NO_LLM = ("gate", "label_gate")
MARKER_MODES = ("bm25_legalbert_markers", *CASCADE_MODES)


class _RankingMixin:
    def __init__(self, *args, ranking_mode="bm25_legalbert", **kwargs):
        if ranking_mode not in RANKING_MODES:
            raise ValueError(
                f"ranking_mode deve essere uno tra: {', '.join(RANKING_MODES)}"
            )
        self.ranking_mode = ranking_mode
        if ranking_mode in MARKER_MODES:
            kwargs["marker_bias"] = float(kwargs.get("marker_bias") or DEFAULT_MARKER_BIAS)
            kwargs["type_markers"] = True
        else:
            # Nessun bonus marker nelle altre modalità
            kwargs["marker_bias"] = 0.0
            kwargs["type_markers"] = False
        if ranking_mode == "bm25":
            if len(args) >= 4:
                args = (*args[:3], False, *args[4:])
            else:
                kwargs["semantic_enabled"] = False
        super().__init__(*args, **kwargs)

    def _candidates(self, query, eligible, vector=None, task=None, target=None):
        if self.ranking_mode == "bm25":
            rankings = [self._ranking(eligible, self._lexical_scores(query))]
            backend, warning = "bm25", None
        elif self.ranking_mode == "legalbert":
            rankings = []
            backend, warning = "legalbert", None
            if self.embeddings is not None and len(eligible):
                try:
                    dense = self.embeddings @ (
                        self._query_vector(query) if vector is None else vector
                    )
                    rankings.append(self._ranking(eligible, dense))
                except Exception as exc:
                    warning = "Ricerca semantica non disponibile: " + type(exc).__name__
            else:
                warning = "Embedding LegalBERT non disponibili"
        else:
            rankings = [self._ranking(eligible, self._lexical_scores(query))]
            backend, warning = "bm25", None
            if self.embeddings is not None and len(eligible):
                try:
                    dense = self.embeddings @ (
                        self._query_vector(query) if vector is None else vector
                    )
                    rankings.append(self._ranking(eligible, dense))
                    backend = "bm25+dense_rrf"
                except Exception as exc:
                    warning = "Ricerca semantica non disponibile: " + type(exc).__name__

        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        if self.ranking_mode in MARKER_MODES:
            markers = self._markers.get(task)
            if markers is not None and fused:
                rows = list(fused)
                overlap = markers.overlap(markers.signature(target or query), rows)
                for i, score in zip(rows, overlap.tolist()):
                    fused[i] *= 1 + self.marker_bias * score
            backend += "+markers"
        candidates = sorted(fused, key=lambda i: (-fused[i], i))[:25]
        return candidates, fused, backend, warning


class RankingFewShotRetriever(_RankingMixin, FewShotRetriever):
    pass


class RankingCascadeRetriever(_RankingMixin, CascadeRetriever):
    def __init__(self, *args, enable_gate=True, **kwargs):
        self.enable_gate = enable_gate
        super().__init__(*args, **kwargs)

    def _gate(self, task, answer):
        if not self.enable_gate:
            return {"decided": False, "reason": "gate disattivato"}
        return super()._gate(task, answer)


def make_ranking_retriever(
    df,
    model,
    embeddings,
    semantic,
    *,
    ranking_mode,
    holdout_fold,
    strategy="hybrid",
    top_k=MAX_EXAMPLES,
    pool_size=10,
    gate_precision=0.9,
    marker_bias=DEFAULT_MARKER_BIAS,
    enable_gate=False,
    query_cache=None,
    label_gate_f1=0.85,
    label_gate_leak=0.05,
    label_gate=None,
):
    # label_gate=None: dipende da ranking_mode; True/False forza (le modalità _votes riusano il retriever di best_v3)
    use_label_gate = ranking_mode in LABEL_GATE_MODES if label_gate is None else label_gate
    use_markers = ranking_mode in MARKER_MODES
    use_adaptive = strategy == "cascade" or ranking_mode in ADAPTIVE_MODES
    use_gate = enable_gate or ranking_mode in CASCADE_MODES
    common = dict(
        holdout_fold=holdout_fold,
        max_examples=top_k,
        max_context_bytes=CONTEXT_BYTES,
        query_cache=query_cache,
        marker_bias=marker_bias if use_markers else 0.0,
        type_markers=use_markers,
        min_label_support=5,
        ranking_mode=ranking_mode,
    )
    if not use_adaptive:
        return RankingFewShotRetriever(df, model, embeddings, semantic, **common)
    return RankingCascadeRetriever(
        df,
        model,
        embeddings,
        semantic,
        min_examples=MIN_EXAMPLES,
        pool_size=pool_size,
        gate_precision=gate_precision,
        enable_gate=use_gate,
        label_gate=use_label_gate,
        label_gate_f1=label_gate_f1,
        label_gate_leak=label_gate_leak,
        label_gate_markers=True,
        **common,
    )


class RankingRetrievers:
    def __init__(self, df, model, embeddings, semantic, args):
        self.df = df
        self.model = model
        self.embeddings = embeddings
        self.semantic = semantic
        self.args = args
        self.query_cache = {}
        self.cache = {}

    def get(self, fold, mode):
        label_gate = mode in LABEL_GATE_MODES   # deciso sulla modalità originale, prima di mapparla su best_v3
        mode = RETRIEVAL_MODE.get(mode, mode)
        bias = self.args.marker_bias if mode in MARKER_MODES else 0.0
        enable_gate = (
            (self.args.gate and self.args.strategy == "cascade")
            or mode in CASCADE_MODES
        )
        key = (fold, mode, self.args.strategy, bias, enable_gate, label_gate)
        if key not in self.cache:
            self.cache[key] = make_ranking_retriever(
                self.df,
                self.model,
                self.embeddings,
                self.semantic,
                ranking_mode=mode,
                holdout_fold=fold,
                strategy=self.args.strategy,
                top_k=self.args.top_k,
                pool_size=self.args.candidates,
                gate_precision=self.args.gate_precision,
                marker_bias=bias,
                enable_gate=enable_gate,
                query_cache=self.query_cache,
                label_gate_f1=self.args.label_gate_f1,
                label_gate_leak=self.args.label_gate_leak,
                label_gate=label_gate,
            )
        return self.cache[key]


def _warn_if_no_semantic(semantic, modes):
    if not semantic and any(m != "bm25" for m in modes):
        print(
            "[WARN] Embedding LegalBERT non disponibili: verifica DEMOSTHENES_SEMANTIC=1 "
            "e DEMOSTHENES_EMBEDDING_MODEL in config.env.",
            file=sys.stderr,
            flush=True,
        )


# Simulazione offline (proxy) senza chiamare Gemini
def run_proxy(args):
    df, model, embeddings, semantic = load_corpus()
    _warn_if_no_semantic(semantic, args.modes)
    retrievers = RankingRetrievers(df, model, embeddings, semantic, args)
    use_gate = args.gate and args.strategy == "cascade"
    adaptive = args.strategy != "hybrid"
    rows_out = []

    for task in args.tasks:
        targets = select_targets(df, task, args.folds, args.limit, SEED)
        for mode in args.modes:
            mode_gate = use_gate or mode in CASCADE_MODES
            if mode_gate:
                for fold in sorted({int(row["split"]) for row in targets}):
                    retrievers.get(fold, mode).gate_reliability(task)

            golds, votes, sizes, sent, millis, covered, same = [], [], [], [], [], [], []
            stopped = gated = gated_right = 0
            backend = ""

            for row in targets:
                retriever = retrievers.get(int(row["split"]), mode)
                started = time.perf_counter()
                result = retriever.retrieve(
                    row["text"],
                    task,
                    row["text"],
                    row["file"],
                    args.top_k,
                    CONTEXT_BYTES,
                )
                millis.append((time.perf_counter() - started) * 1000)
                backend = result["backend"]
                outputs = [
                    {e["output"]} if task == "element" else set(e["output"])
                    for e in result["examples"]
                ]
                gold = set(gold_labels(row, task))
                golds.append(gold)
                predicted = vote(outputs, task)
                lgate = result.get("label_gate") if mode in LABEL_GATE_MODES else None
                if lgate:
                    predicted = ((predicted - set(lgate["absent"])) | set(lgate["present"])
                                 or set(lgate["fallback"]))
                    if mode in V3_MODES and not lgate.get("decided"):
                        predicted = set(prior_filter(
                            task, predicted, lgate, row["text"], result["allowed_labels"])[0])
                votes.append(predicted)
                covered.append(
                    len(gold & set().union(*outputs)) / len(gold) if outputs else 0.0
                )
                same.append(any(output == gold for output in outputs))
                stopped += bool(result.get("adaptive", {}).get("agreement"))
                gate = result.get("gate") or {}
                if lgate and lgate["decided"]:
                    gate = {"decided": True, "labels": lgate["present"]}
                    votes[-1] = set(lgate["present"])
                elif lgate and gate.get("decided"):
                    gate = {"decided": True, "labels": sorted(
                        (set(gate["labels"]) - set(lgate["absent"])) | set(lgate["present"])
                        or set(lgate["fallback"]))}
                if mode_gate and gate.get("decided"):
                    gated += 1
                    gated_right += set(gate["labels"]) == gold
                    sizes.append(0)
                    sent.append(0)
                else:
                    sizes.append(0 if mode in BATCH_MODES else len(outputs))
                    sent.append(0 if mode in BATCH_MODES else
                        json_bytes(
                            render_demonstrations(
                                result["examples"], True, include_rank=mode in PROMPT_V2_MODES
                            )[0]
                        )
                    )

            if not targets:
                continue

            mode_adaptive = adaptive or mode in ADAPTIVE_MODES
            rows_out.append([
                task,
                mode,
                backend,
                len(targets),
                f"{macro_f1(golds, votes):.3f}",
                f"{np.mean(covered):.3f}",
                f"{np.mean(same):.3f}",
                f"{100 * stopped / len(targets):.0f}%" if mode_adaptive else "-",
                f"{100 * gated / len(targets):.1f}%" if mode_gate else "-",
                f"{gated_right / gated:.3f}" if gated else "-",
                f"{np.mean(sizes):.2f}",
                f"{np.mean(sent):.0f}",
                f"{np.mean(millis):.1f}",
                f"{np.percentile(millis, 95):.1f}",
            ])

    print(
        table(
            [
                "task",
                "tecnica",
                "backend",
                "n",
                "macroF1 voto",
                "copertura gold",
                "insieme gold",
                "vicini concordi",
                "senza LLM",
                "esatte gate",
                "esempi",
                "byte demo",
                "ms medi",
                "ms p95",
            ],
            rows_out,
        )
    )


# Esegue le classificazioni con Gemini in parallelo gestendo pause, retry e salvataggio
async def classify_all(args, client, model_name, retrievers, jobs, done):
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    gate_lock = asyncio.Lock()
    last_start = 0.0

    async def pace():
        nonlocal last_start
        if args.min_interval <= 0:
            return
        async with gate_lock:
            wait = last_start + args.min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            last_start = time.monotonic()

    pending = [
        job
        for job in jobs
        if (job[0], job[1], job[2]["file"] + ":" + str(job[2]["id"]), job[3]) not in done
    ]

    # Modalità _votes: esegue prima retrieval e gate per salvare subito i passaggi senza LLM,
    # poi raggruppa solo i passaggi che richiedono Gemini (stessa sentenza, ordine di testo, --batch-size)
    grouped = defaultdict(list)
    for job in pending:
        if job[0] in BATCH_MODES:
            grouped[(job[0], job[1], job[3], job[2]["file"])].append(job)
    zero = {"prompt_token_count": 0, "candidates_token_count": 0, "total_token_count": 0}
    batches = []
    gate_resolved = 0
    for (mode, task, signature, _file), group in grouped.items():
        group.sort(key=lambda j: (float(j[2].get("start") or 0), str(j[2]["id"])))
        fold = int(group[0][2]["split"])
        retrieve_fn = local_retrieve(retrievers.get(fold, mode))
        llm_group = []
        for _mode, _task, row, _sig in group:
            t0 = time.perf_counter()
            item = await _prepare_item(
                retrieve_fn,
                row["text"],
                task,
                row["file"],
                args.top_k,
                CONTEXT_BYTES,
                True,                          # gate per passaggio
                mode in LABEL_GATE_MODES,      # gate per etichetta: mai attivo (LABEL_GATE_MODES è vuoto)
            )
            if item["decided"]:
                elapsed = round(time.perf_counter() - t0, 3)
                by, labels, used = item["decided"]
                result = _item_outcome(
                    item,
                    {"status": "ok", "labels": labels, "used_example_ids": used, "explanation": ""},
                    by,
                    {"model_calls": 0, "prompt_demo_bytes": 0, "token_usage": None, "elapsed_seconds": elapsed},
                )
                retrieved = compact_retrieved(result.get("examples") or [])
                record = {
                    "arm": mode,
                    "task": task,
                    "key": row["file"] + ":" + str(row["id"]),
                    "fold": int(row["split"]),
                    "gold": gold_labels(row, task),
                    "model": model_name,
                    "config": signature,
                    "status": result["status"],
                    "labels": result["labels"],
                    "decided_by": result["decided_by"],
                    "examples": 0,
                    "retrieval_calls": result["metrics"]["retrieval_calls"],
                    "model_calls": 0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "call_prompt_tokens": None,
                    "batch_size": 0,
                    "batch_index": None,
                    "backend": (result["retrievals"] or [{}])[0].get("backend"),
                    "retrieved": retrieved,
                    "used_example_ids": result.get("used_example_ids") or [],
                    "explanation": "",
                    "gate": result.get("gate"),
                    "label_gate": result.get("label_gate"),
                    "prior_filter": None,
                    "gold_in_examples": gold_coverage(gold_labels(row, task), retrieved, task),
                    "error": None,
                    "elapsed_s": elapsed,
                }
                with args.output.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                gate_resolved += 1
                finished += 1
            else:
                llm_group.append((row, item))
        for i in range(0, len(llm_group), args.batch_size):
            chunk = llm_group[i:i + args.batch_size]
            batches.append((mode, task, [c[0] for c in chunk], [c[1] for c in chunk], signature))
    if grouped:
        llm_passages = sum(len(b[2]) for b in batches)
        print(
            f"[batch] {gate_resolved} risolti dal gate (0 chiamate LLM), "
            f"{llm_passages} passaggi da inviare in {len(batches)} chiamate API",
            file=sys.stderr,
            flush=True,
        )

    async def one_batch(mode, task, rows, prepared_items, signature):
        nonlocal finished
        fold = int(rows[0]["split"])
        records = [{
            "arm": mode,
            "task": task,
            "key": row["file"] + ":" + str(row["id"]),
            "fold": int(row["split"]),
            "gold": gold_labels(row, task),
            "model": model_name,
            "config": signature,
        } for row in rows]
        results, call_error = None, None
        async with semaphore:
            for attempt in range(args.retries + 1):
                await pace()
                started = time.perf_counter()
                try:
                    results = await classify_batch_with_rag(
                        client,
                        local_retrieve(retrievers.get(fold, mode)),
                        model_name,
                        [row["text"] for row in rows],
                        task=task,
                        exclude_doc_ids=[row["file"] for row in rows],
                        top_k=args.top_k,
                        max_context_bytes=CONTEXT_BYTES,
                        use_gate=True,
                        codebook=["type", "scheme"],
                        label_gate=mode in LABEL_GATE_MODES,
                        v3=mode in V3_MODES,
                        class_itpr=mode in CI_MODES,
                        rescue=mode in RESCUE_MODES,
                        prepared_items=prepared_items,
                        include_demos=mode in DEMO_MODES,
                        class_cue_filter=mode in CLASS_FILTER_MODES,
                    )
                    call_error = None
                    break
                except Exception as exc:
                    call_error = f"{type(exc).__name__}: {exc}"[:300]
                    if isinstance(exc, ValueError) or attempt == args.retries:
                        print(f"[error] {mode} {task} batch {records[0]['key']}+{len(rows) - 1} -> {call_error}"[:160],
                              file=sys.stderr, flush=True)
                        break
                    is_429 = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                    wait = (15.0 * (attempt + 1)) if is_429 else (args.retry_wait * 2**attempt)
                    wait += random.uniform(0, 1.5)
                    print(f"[retry {attempt + 1}/{args.retries}] {mode} {task} batch {records[0]['key']} -> "
                          f"{type(exc).__name__} (attesa {wait:.1f}s)", file=sys.stderr, flush=True)
                    await asyncio.sleep(wait)
            elapsed = time.perf_counter() - started
        for record, result in zip(records, results or [None] * len(rows)):
            if result is None or "error" in result:
                usage = (result or {}).get("token_usage") or {}
                record.update({
                    "status": "error",
                    "labels": [],
                    "decided_by": "llm",
                    "error": call_error if result is None else result["error"],
                    "batch_size": (result or {}).get("batch", {}).get("size", len(rows)),
                    "prompt_tokens": usage.get("prompt_token_count"),
                    "output_tokens": usage.get("candidates_token_count"),
                })
            else:
                usage = result["metrics"]["token_usage"] or {}
                if result["decided_by"] in NO_LLM:
                    usage = zero
                retrieved = compact_retrieved(result.get("examples") or [])
                batch = result.get("batch") or {}
                record.update({
                    "status": result["status"],
                    "labels": result["labels"],
                    "decided_by": result["decided_by"],
                    "examples": (
                        0
                        if result["decided_by"] in NO_LLM
                        else (
                            result["metrics"].get("demos_sent", 0)
                            if mode in DEMO_MODES
                            else (0 if mode in BATCH_MODES else result["metrics"]["examples_count"])
                        )
                    ),
                    "retrieval_calls": result["metrics"]["retrieval_calls"],
                    "model_calls": result["metrics"]["model_calls"],
                    "prompt_tokens": usage.get("prompt_token_count"),
                    "output_tokens": usage.get("candidates_token_count"),
                    "total_tokens": usage.get("total_token_count"),
                    "call_prompt_tokens": usage.get("call_prompt_token_count"),
                    "batch_size": batch.get("size", 0),
                    "batch_index": batch.get("index"),
                    "backend": (result["retrievals"] or [{}])[0].get("backend"),
                    "retrieved": retrieved,
                    "used_example_ids": result.get("used_example_ids") or [],
                    "explanation": result.get("explanation") or "",
                    "gate": result.get("gate"),
                    "label_gate": result.get("label_gate"),
                    "prior_filter": result.get("prior_filter"),
                    "gold_in_examples": gold_coverage(record["gold"], retrieved, task),
                    "error": None,
                })
            # latenza ripartita sui passaggi della chiamata
            record["elapsed_s"] = round(elapsed / len(rows), 3)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            finished += 1
            if finished % 20 == 0 or finished == len(pending):
                print(f"[{finished}/{len(pending)}]", file=sys.stderr, flush=True)

    await asyncio.gather(*(one_batch(*b) for b in batches))


# Prepara i test mancanti, li manda a Gemini e stampa la tabella finale
def run_llm(args):
    from google import genai
    from google.genai import types
    from rag_config import GEMINI_API_KEY, MODEL_NAME

    if not GEMINI_API_KEY:
        raise SystemExit(
            "GEMINI_API_KEY non trovata. Impostala in config.env o nell'ambiente."
        )
    df, model, embeddings, semantic = load_corpus()
    _warn_if_no_semantic(semantic, args.modes)
    retrievers = RankingRetrievers(df, model, embeddings, semantic, args)
    use_gate = args.gate and args.strategy == "cascade"
    jobs = []
    for task in args.tasks:
        targets = select_targets(df, task, args.folds, args.limit, SEED)
        for mode in args.modes:
            mode_gate = use_gate or mode in CASCADE_MODES
            cfg = {
                "ranking_mode": mode,
                "strategy": args.strategy,
                "compact": True,
                "gate": mode_gate,
                "k": args.top_k,
                "k_min": MIN_EXAMPLES,
                "candidates": args.candidates,
                "bytes": CONTEXT_BYTES,
                "semantic": bool(semantic) if mode != "bm25" else False,
                "gate_precision": args.gate_precision if mode_gate else None,
                "marker_bias": (
                    args.marker_bias if mode in MARKER_MODES else 0.0
                ),
                "min_label_support": 5,
            }
            if mode in CODEBOOK_MODES:
                cfg["codebook"] = ["type", "scheme"]
            if mode in LABEL_GATE_MODES:
                cfg["label_gate"] = {"f1": args.label_gate_f1, "leak": args.label_gate_leak}
            elif mode in LABEL_GATE_REMOVED:
                cfg["label_gate"] = False
            if mode in PROMPT_V2_MODES:
                cfg["prompt_v2"] = True
            if mode in V3_MODES:
                cfg["v3"] = True
            if mode in BATCH_MODES:
                # votes/demos restano nella firma per confrontare i record con le esecuzioni precedenti
                cfg["batch_size"] = args.batch_size
                cfg["votes"] = True
                cfg["demos"] = mode in DEMO_MODES
            if mode in EN_MODES:
                cfg["lang"] = "en"
            if mode in CI_MODES:
                cfg["class_itpr"] = True
            if mode in RESCUE_MODES:
                cfg["itpr_rescue"] = True
            if mode in CLASS_FILTER_MODES:
                cfg["class_cue_filter"] = True
            signature = json.dumps(cfg, sort_keys=True)
            jobs += [(mode, task, row, signature) for row in targets]

    done = {
        (r["arm"], r["task"], r["key"], r.get("config"))
        for r in read_records(args.output)
        if r.get("status") != "error" and r.get("model") == MODEL_NAME
    }
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=int(args.timeout * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    asyncio.run(classify_all(args, client, MODEL_NAME, retrievers, jobs, done))
    print(report(read_records(args.output), tasks=args.tasks, modes=args.modes))


MIN_SUPPORT = 3


def _label_counts(golds, predictions, label):
    tp = sum(label in g and label in p for g, p in zip(golds, predictions))
    fp = sum(label not in g and label in p for g, p in zip(golds, predictions))
    fn = sum(label in g and label not in p for g, p in zip(golds, predictions))
    return tp, fp, fn


# Legge il file JSONL e stampa la tabella di confronto sui passaggi comuni alle tecniche
def report(
    records,
    include_errors=True,
    error_examples=2,
    all_errors=False,
    tasks=None,
    modes=None,
):
    latest = {}
    for record in records:
        if record.get("arm") in RANKING_MODES:
            slot = (record["arm"], record["task"], record["key"])
            prev = latest.get(slot)
            if (
                prev is None
                or record.get("status") != "error"
                or prev.get("status") == "error"
            ):
                latest[slot] = record

    by_task = defaultdict(lambda: defaultdict(dict))
    for (mode, task, key), record in latest.items():
        if tasks and task not in tasks:
            continue
        if modes and mode not in modes:
            continue
        by_task[task][mode][key] = record

    mean = lambda values: (f"{np.mean(values):.0f}" if values else "-")
    rows = []
    label_rows = []
    selected_groups = []
    for task in sorted(by_task):
        task_modes = by_task[task]
        common = set.intersection(*(set(v) for v in task_modes.values()))
        for mode in [m for m in RANKING_MODES if m in task_modes]:
            items = [task_modes[mode][key] for key in sorted(common)]
            if not items:
                continue
            selected_groups.append((task, mode, items))
            golds = [set(r["gold"]) for r in items]
            predictions = [set(r["labels"]) for r in items]
            valid = [r for r in items if r["status"] != "error"]
            latency = [r["elapsed_s"] for r in valid]
            per_label = {}
            for label in set().union(*golds, *predictions):
                tp, fp, fn = _label_counts(golds, predictions, label)
                per_label[label] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
            label_rows.append((task, mode, per_label,
                               Counter(label for g in golds for label in g)))
            rows.append([
                task,
                mode,
                len(items),
                f"{macro_f1(golds, predictions):.3f}",
                f"{weighted_f1(golds, predictions):.3f}",
                f"{np.mean([g == p for g, p in zip(golds, predictions)]):.3f}",
                f"{100 * np.mean([r['status'] == 'insufficient_context' for r in items]):.1f}%",
                f"{100 * np.mean([r['status'] == 'error' for r in items]):.1f}%",
                f"{100 * np.mean([r.get('decided_by') in NO_LLM for r in items]):.1f}%",
                mean([r["prompt_tokens"] for r in valid if r.get("prompt_tokens") is not None]),
                mean([r["output_tokens"] for r in valid if r.get("output_tokens") is not None]),
                mean([r["total_tokens"] for r in valid if r.get("total_tokens") is not None]),
                f"{np.mean([r['model_calls'] for r in valid]):.2f}" if valid else "-",
                f"{np.mean([r['examples'] for r in valid]):.2f}" if valid else "-",
                f"{np.mean(latency):.2f}" if valid else "-",
                f"{np.percentile(latency, 95):.2f}" if valid else "-",
            ])

    if not rows:
        return "Nessun risultato confrontabile."

    output = [
        table(
            [
                "task",
                "tecnica",
                "n",
                "macroF1",
                "weightedF1",
                "esatte",
                "astenute",
                "errori",
                "senza LLM",
                "token in",
                "token out",
                "token tot",
                "chiamate",
                "esempi",
                "s medi",
                "s p95",
            ],
            rows,
        )
    ]
    output.append(
        f"\nF1 per etichetta (supporto gold tra parentesi; * = meno di {MIN_SUPPORT} casi gold):"
    )
    for task in sorted({r[0] for r in label_rows}):
        task_rows = [r for r in label_rows if r[0] == task]
        support = task_rows[0][3]
        names = sorted(set().union(*(r[2] for r in task_rows)))
        headers = ["tecnica"] + [
            f"{n} ({support[n]}){'*' if support[n] < MIN_SUPPORT else ''}" for n in names
        ]
        output.append(f"[{task}]")
        output.append(table(
            headers,
            [[mode] + [f"{per_label[n]:.2f}" if n in per_label else "-" for n in names]
             for _, mode, per_label, _ in task_rows],
        ))
    if not include_errors:
        return "\n".join(output)

    all_wrong = [
        r
        for _, _, items in selected_groups
        for r in items
        if r["status"] != "error" and set(r["gold"]) != set(r["labels"])
    ]
    texts = _enrich_errors(all_wrong)
    err_rows = []
    traces = []
    for task, mode, items in selected_groups:
        wrong = [
            r
            for r in items
            if r["status"] != "error" and set(r["gold"]) != set(r["labels"])
        ]
        covs = Counter(
            r.get("gold_in_examples")
            or gold_coverage(r["gold"], r.get("retrieved"), task)
            for r in wrong
        )
        deciders = Counter(r.get("decided_by") or "?" for r in wrong)
        err_rows.append([
            task,
            mode,
            len(items),
            len(wrong),
            covs["esatto"],
            covs["sparso"],
            covs["parziale"],
            covs["assente"],
            deciders["llm"],
            deciders["gate"] + deciders["label_gate"],
        ])
        if all_errors:
            picked = wrong
        elif error_examples > 0 and wrong:
            picked = []
            for want in ("assente", "parziale", "esatto", "sparso"):
                for r in wrong:
                    cov = r.get("gold_in_examples") or gold_coverage(
                        r["gold"], r.get("retrieved"), task
                    )
                    if cov == want and r not in picked and len(picked) < error_examples:
                        picked.append(r)
                        break
            for r in wrong:
                if r not in picked and len(picked) < error_examples:
                    picked.append(r)
        else:
            picked = []
        for r in picked:
            traces.append(_format_error_trace(r, texts.get(r["key"], "")))

    output.append("\nAnalisi errori (gold negli esempi recuperati):")
    output.append(
        table(
            [
                "task",
                "tecnica",
                "n",
                "sbagliati",
                "gold esatto",
                "gold sparso",
                "parziale",
                "gold assente",
                "err LLM",
                "err gate",
            ],
            err_rows,
        )
    )
    if traces:
        output.append("\nPassaggi decisionali (esempi di errori):")
        output.append("\n\n".join(traces))
    return "\n".join(output)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Confronto tra tecniche di retrieval (proxy) e configurazioni con LLM (llm)"
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p, limit):
        p.add_argument(
            "--modes",
            nargs="+",
            choices=list(RANKING_MODES),
            default=list(RANKING_MODES),
            help="Tecniche di ranking da confrontare (default: tutte)",
        )
        p.add_argument(
            "--marker-bias",
            type=float,
            default=DEFAULT_MARKER_BIAS,
            help=f"Peso bonus marker per bm25_legalbert_markers (default: {DEFAULT_MARKER_BIAS})",
        )
        p.add_argument(
            "--tasks",
            nargs="+",
            choices=list(TASK_COLUMNS),
            default=list(TASK_COLUMNS),
            help="Task da valutare (default: element type scheme)",
        )
        p.add_argument(
            "--folds",
            nargs="+",
            type=int,
            choices=range(1, 6),
            default=list(range(1, 6)),
            help="Fold di test da includere (default: 1 2 3 4 5)",
        )
        p.add_argument(
            "--limit",
            type=int,
            default=limit,
            help=f"Limite di passaggi per task (default: {limit}, 0 = tutti)",
        )
        p.add_argument(
            "--top-k",
            type=int,
            default=MAX_EXAMPLES,
            help=f"Numero massimo di esempi recuperati (default: {MAX_EXAMPLES})",
        )
        p.add_argument(
            "--strategy",
            choices=list(STRATEGIES),
            default="hybrid",
            help="Strategia di selezione degli esempi (default: hybrid)",
        )
        p.add_argument(
            "--gate",
            action="store_true",
            help="Attiva il gate di skip LLM (solo con --strategy cascade)",
        )
        p.add_argument(
            "--candidates",
            type=int,
            default=10,
            help="Dimensione pool candidati per cascade (default: 10)",
        )
        p.add_argument(
            "--gate-precision",
            type=float,
            default=0.9,
            help="Precisione minima richiesta dal gate (default: 0.9)",
        )
        p.add_argument(
            "--label-gate-f1",
            type=float,
            default=0.85,
            help="Gate per etichetta: F1 out-of-fold minima per poter bloccare un'etichetta",
        )
        p.add_argument(
            "--label-gate-leak",
            type=float,
            default=0.05,
            help="Gate per etichetta: quota massima di casi dell'altra classe dentro una soglia",
        )

    common(commands.add_parser("proxy", help="Confronto offline senza LLM"), 0)

    llm = commands.add_parser("llm", help="Confronto con Gemini")
    # 50 passaggi danno IC95 larghi ~0.2 sul macro F1 di scheme: default 200
    common(llm, 200)
    llm.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "results" / "rag_ranking_compare.jsonl",
        help="File JSONL di output (default: results/rag_ranking_compare.jsonl)",
    )
    llm.add_argument("--concurrency", type=int, default=4)
    llm.add_argument("--retries", type=int, default=4)
    llm.add_argument("--retry-wait", type=float, default=2.0)
    llm.add_argument(
        "--timeout",
        type=float,
        default=35.0,
        help="Timeout HTTP in secondi per singola chiamata Gemini",
    )
    llm.add_argument("--min-interval", type=float, default=0.0)
    llm.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Passaggi della stessa sentenza per chiamata nelle modalità *_votes (default: 8)",
    )

    rep = commands.add_parser("report", help="Riepilogo file JSONL")
    rep.add_argument("file", type=Path)
    rep.add_argument("--tasks", nargs="+", choices=list(TASK_COLUMNS))
    rep.add_argument("--modes", nargs="+", choices=list(RANKING_MODES))
    rep.add_argument(
        "--no-errors",
        action="store_true",
        help="Stampa solo la tabella principale senza l'analisi degli errori",
    )
    rep.add_argument(
        "--error-examples",
        type=int,
        default=2,
        help="Numero di errori con traccia decisionale da mostrare per task/tecnica",
    )
    rep.add_argument(
        "--all-errors",
        action="store_true",
        help="Mostra la traccia decisionale di tutti i casi sbagliati",
    )

    args = parser.parse_args(argv)
    if args.command == "llm" and any(m not in BATCH_MODES for m in args.modes):
        parser.error("con llm le modalità ammesse sono: " + ", ".join(BATCH_MODES))
    if args.command == "llm" and getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size deve essere almeno 1")
    if args.command == "llm" and (
        args.retry_wait < 0 or args.min_interval < 0 or args.timeout <= 0
    ):
        parser.error(
            "--retry-wait e --min-interval non possono essere negativi; --timeout deve essere > 0"
        )
    if args.command in ("proxy", "llm"):
        args.folds = set(args.folds)
    return args


def main(argv=None):
    args = parse_args(argv)
    load_env()
    if args.command == "proxy":
        run_proxy(args)
    elif args.command == "llm":
        run_llm(args)
    else:
        print(
            report(
                read_records(args.file),
                include_errors=not args.no_errors,
                error_examples=args.error_examples,
                all_errors=args.all_errors,
                tasks=args.tasks,
                modes=args.modes,
            )
        )


if __name__ == "__main__":
    main()
