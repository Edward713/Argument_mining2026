# Hybrid system (local classifier + LLM)

The local classifier (`rag_nollm.py`) labels every passage for free, and its probability tells how likely a
decision is to be wrong. The hybrid system asks the LLM only about the labels the local classifier is unsure of:

- a label is uncertain when its local probability p is in (band, 1 - band), with band 0.3 in the thesis;
- **ceiling rule**: an uncertain label goes to the LLM only if, on the training folds, the local classifier is not
  demonstrably (one-sided 95% lower bound, resampling judgments) at the level of two human experts. The expert
  ceiling is the F1 of one expert against the other, derived from the kappa published with the corpus;
- a passage reaches the LLM only if it has at least one such label, and the LLM decides only those labels;
  every other label keeps the local decision.

| File | What it does |
|---|---|
| `cascata.py` | Offline analysis from saved runs: complementarity and oracle, calibration, cost-quality curve over the band |
| `tetto.py` | Ceiling rule: simulation on saved answers (`simula`), evaluation of a real run (`valuta`), per-label table (`tabella`) |
| `finale.py` | Real runs with Gemini or another model: final configuration (`pipeline`) and hybrid system (`ibrido`) |
| `altro_llm.py` | Runs the pipeline with a non-Gemini model through an OpenAI-compatible API, replacing the Gemini client at run time |

## Offline analysis (no API calls)

The full Gemini runs are split by task: `results/config9_finale_gemini35.jsonl` for `scheme`,
`results/finale_gemini_type.jsonl` for `type`. The local predictions default to `results/nollm_predictions.jsonl`.

```bash
python router_study/cascata.py calibrazione
python router_study/cascata.py complementarita --llm results/config9_finale_gemini35.jsonl --tasks scheme
python router_study/cascata.py complementarita --llm results/finale_gemini_type.jsonl --tasks type
python router_study/cascata.py curva --llm results/config9_finale_gemini35.jsonl --tasks scheme --csv router_study/curva_scheme.csv
python router_study/tetto.py simula --llm results/config9_finale_gemini35.jsonl --band 0.3 --tasks scheme --dettagli
```

In the simulation the tokens of a passage sent to the LLM are those the full run spent on it. With fewer passages
per batch the real cost is higher (33 tokens per passage measured on `scheme` against 18 estimated), so the cost
has to be confirmed by a real run; the quality was predicted within a few thousandths.

`tetto.py tabella` needs LLM runs that contain both tasks on the same passages, which is not the case for the
current Gemini runs.

## Real runs

`--senza-contesto` is needed to run the final configuration of the thesis (without it `finale.py` runs the variant
with the sentence context, which was not adopted).

```bash
python router_study/finale.py ibrido --senza-contesto --band 0.3 --tetto --tasks scheme type --limit 0 --dry-run
python router_study/finale.py ibrido --senza-contesto --band 0.3 --tetto --tasks scheme type --limit 0 \
    --output results/ibrido_gemini.jsonl
python router_study/tetto.py valuta --run results/ibrido_gemini.jsonl --tasks scheme type
```

## Second model (MiniMax M3.1 Flash on NVIDIA)

`altro_llm.py` and `finale.py --provider` replace the Gemini client with one for an OpenAI-compatible API: same
system instruction, payload, temperature 0 and response schema; token usage is saved under the same field names
and the model id goes in the `model` field of each record. The provider's key goes in `config.env`
(`NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `CEREBRAS_API_KEY` or `MISTRAL_API_KEY`).

```bash
python router_study/altro_llm.py --provider nvidia modelli
python router_study/altro_llm.py --provider nvidia --model minimaxai/minimax-m3.1-flash \
    llm --tasks type scheme --limit 0 --modes bm25_legalbert_best_v3_votes_en_ci_rescue \
    --concurrency 1 --min-interval 2 --output results/definitive_minimax.jsonl
python router_study/altro_llm.py --provider nvidia --model minimaxai/minimax-m3.1-flash \
    llm --tasks scheme --limit 0 --modes bm25_legalbert_best_v3_votes_en_ci_rescue_demos \
    --concurrency 1 --min-interval 2 --output results/config11_definitive_minimax.jsonl
python router_study/finale.py --provider nvidia --model minimaxai/minimax-m3.1-flash ibrido --senza-contesto \
    --band 0.3 --tetto --tasks scheme type --limit 0 --concurrency 1 --min-interval 2 --output results/ibrido_minimax.jsonl
```

The two models use different tokenizers, so the cost of the hybrid system is compared as a share of the full
pipeline of the same model. Free-tier limits change: check the provider's console.
