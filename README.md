# Legal argument mining on CJEU rulings: dynamic few-shot LLM, local classifier and hybrid system

Code of my M.Sc. thesis. The task is to label the premises of the DEMOSTHENES corpus (Grundler et al., 2022:
40 judgments of the Court of Justice of the EU on fiscal state aid) with:

- **type**: factual (`F`), legal (`L`) or both, on 2,381 premises;
- **scheme**: the argumentation schemes of legal premises (`Aut`, `Class`, `Itpr`, `Prec`, `Princ`, `Rule`), on 943
  premises. `Tele` (2 cases) is excluded from every measure.

The `element` task (premise vs conclusion) is not covered. Every evaluation uses 5 folds split by judgment, so a
passage is never classified with examples from its own judgment.

The thesis compares three systems:

1. a **dynamic few-shot pipeline with an LLM** (Gemini 3.5 Flash Lite; MiniMax M3.1 Flash as a second model);
2. a **local classifier** that makes no LLM call;
3. a **hybrid system**: the local classifier decides the labels it is sure about, and the LLM is asked only about
   the uncertain ones, and only for the labels on which the local classifier has not yet reached the agreement
   between two human experts (ceiling rule).

## The data

`demosthenes_updated_json/` holds one JSON file per judgment (the original XML is in `demosthenes_updated/`), with
the plain text and the annotated spans. `info_start.txt` has my notes (in Italian) on the format.

## The LLM pipeline (final configuration)

For each passage:

1. **Retrieval** of similar annotated passages from the training folds: BM25 and `legal-bert-small-uncased`
   embeddings fused with RRF, then re-ranked with regex markers of legal sources (articles, cases, Advocate
   General...). 3 to 5 distinct examples are kept.
2. **Direct answer when the examples agree**: if the first 3 examples have the same labels and that situation is
   reliable on the training set, the passage gets those labels without any LLM call (about 41% of `type`).
3. **Prompt** (in English): label definitions (codebook), the regex cues found in the passage, and the **labels of
   the retrieved examples** (how many examples carry each label), not their texts. The model writes a reasoning of
   at most 15 words before the labels. Up to 8 consecutive passages of the same judgment go in one call.
4. **Class filter**: `Class` is removed when the text has none of the typical forms of a legal definition or test.

The variant **with the texts of the examples** adds the retrieved passages to the prompt. On the whole corpus it
gives the same quality as the final configuration with more than three times the tokens.

## What's in the folder

| Path | What it does |
|---|---|
| `rag_ranking_compare.py` | Offline comparison of retrieval techniques (`proxy`), LLM runs of the final configuration and of the variant with example texts (`llm`), summaries (`report`) |
| `ablation/ablation_config9.py` | Engine of the ablation studies (flags, prompt, batches, post-processing, report) |
| `ablation/ablation_nolabelgate.py` | Ablation of the final configuration (one component removed or added at a time) |
| `ablation/ablation_config11.py` | Ablation of the configuration with example texts |
| `rag_nollm.py` | Local classifier without LLM (nested evaluation on all folds) |
| `router_study/` | Hybrid system: offline simulation, ceiling rule, real runs, other LLMs (see its README) |
| `rag_mod/` | Retrieval, regex markers, gates and the LLM classifier |
| `rag_compare.py`, `pre_agent.py`, `data_utils.py`, `rag_config.py` | Corpus loading, embeddings cache, metrics, configuration |
| `results/` | Raw `.jsonl` outputs of the runs used in the thesis |
| `.rag_cache/` | Cached embeddings and first-level predictions of the local classifier (rebuilt if deleted, but the embeddings need `sentence-transformers`) |

## Reproducing the results of the thesis

All commands are run from this folder. Commands that call an LLM accept `--dry-run` (ablation and `finale.py`)
or `--limit N` to try them on a few passages first, and an interrupted run resumes from its `--output`.

| Thesis | Command | Output |
|---|---|---|
| Retrieval comparison (ch. 6) | `python rag_ranking_compare.py proxy --modes bm25 legalbert bm25_legalbert bm25_legalbert_markers --tasks type scheme --limit 0` | `results/retrieval_offline.txt` |
| Final configuration, `scheme` (ch. 7) | `python rag_ranking_compare.py llm --modes bm25_legalbert_best_v3_votes_en_ci_rescue --tasks scheme --limit 0 --output results/config9_finale_gemini35.jsonl` | same |
| Final configuration, `type` (ch. 7) | `python router_study/finale.py pipeline --senza-contesto --tasks type --limit 0 --output results/finale_gemini_type.jsonl` | same |
| Ablation on the 150-passage sample (ch. 7) | `python ablation/ablation_nolabelgate.py run --arms base no_codebook no_cues no_neighbour_labels no_reasoning_cue no_retrieval_markers --tasks scheme --limit 150` | `results/ablation_nolabelgate.jsonl` |
| Variant with example texts on the sample (ch. 7) | `python rag_ranking_compare.py llm --modes bm25_legalbert_best_v3_votes_en_ci_rescue_demos --tasks scheme type --limit 150 --output results/full_config11_nolabelgate.jsonl` | same |
| Ablation of the variant with example texts (ch. 7) | `python ablation/ablation_config11.py run --arms all --tasks scheme type --limit 150` | `results/ablation_config11.jsonl` |
| Sentence context and Class filter on the corpus (ch. 7) | `batch_context` arm run on all `scheme` passages; `no_class_filter` recomputed from its saved answers | `results/ablation_nolabelgate_corpus.jsonl` |
| Example texts, cues, reasoning on the corpus (ch. 7) | `python ablation/ablation_nolabelgate.py run --arms demos no_cues no_reasoning_cue --tasks scheme --limit 0 --output results/ablazione_corpus_scheme.jsonl`, then `import-base --input results/config9_finale_gemini35.jsonl --source-arm bm25_legalbert_best_v3_votes_en_ci_rescue` and `report` on the same file | `results/ablazione_corpus_scheme.jsonl` |
| Local classifier (ch. 8) | `python rag_nollm.py eval` (and `--tfidf svc`, `--tfidf both` for the two variants) | `results/nollm_predictions*.jsonl` |
| Hybrid system: simulation (ch. 9) | `python router_study/cascata.py complementarita/calibrazione/curva ...`, `python router_study/tetto.py simula ...` | printed |
| Hybrid system: real run (ch. 9) | `python router_study/finale.py ibrido --senza-contesto --band 0.3 --tetto --tasks scheme type --limit 0 --output results/ibrido_gemini.jsonl` | same |
| Second model (ch. 10) | see `router_study/README.md` | `results/definitive_minimax.jsonl`, `results/config11_definitive_minimax.jsonl`, `results/ibrido_minimax.jsonl` |

`ablation/ablation_nolabelgate.py report --output <file>` and `ablation/ablation_config11.py report --output <file>`
print the tables with differences and 95% confidence intervals obtained by resampling judgments.

## Running it

```bash
pip install -r requirements-rag.txt
```

Put the key in `config.env` (it is in `.gitignore`):

```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
DEMOSTHENES_SEMANTIC=1
DEMOSTHENES_EMBEDDING_MODEL=nlpaueb/legal-bert-small-uncased
RAG_STRATEGY=hybrid
```

Without `sentence-transformers` the retrieval silently falls back to BM25 only, so the results change: check that
the records say `"backend": "bm25+dense_rrf+markers"`.

## Notes

- Code comments and some messages are in Italian.
- Mode and arm names in the code keep their historical names: `config9` / `bm25_legalbert_best_v3_votes_en_ci_rescue`
  is the final configuration, `config11` / `..._demos` is the variant with example texts, `neighbour_labels` are the
  labels of the retrieved examples.
- The corpus comes from its authors (Grundler et al., 2022, "Detecting arguments in CJEU decisions on fiscal state
  aid", ArgMining 2022): see `LICENSE.txt` for terms and citation.
