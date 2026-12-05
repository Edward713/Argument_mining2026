# Demosthenes + few-shot RAG

The idea: take the
[DEMOSTHENES](2022.argmining-1.14.pdf) corpus (argument mining on EU Court of
Justice judgments) and see how far you can get by asking an LLM to label
passages, but showing it a handful of similar, already-annotated examples
first (retrieval-augmented few-shot prompting) instead of fine-tuning anything.

## The data

The corpus is a set of 40 judgments about state aid, one JSON file each in
`demosthenes_updated_json/` (the original XML versions are in
`demosthenes_updated/`). Every judgment has its plain text plus a list of
annotated spans. Each span is one node of an argument:

- **element**: is it a premise (`prem`) or a conclusion (`conc`)?
- **type**: what kind of premise it is, e.g. facts vs. law, or a reference to
  the case, a rule, a precedent...
- **scheme**: where the premise comes from (a rule, a precedent, an
  interpretation, an authority...)

Spans are linked to each other through support/attack relations, but this
project only cares about labelling the single passages. `info_start.txt` has my
(Italian) notes on the JSON format.

The documents are split into 5 folds. When I classify something, one fold is
kept out of the example pool, so the model never sees its own test data.

## How it works

For each passage to classify:

1. **Retrieve** the most similar annotated passages from the training folds.
   Similarity is a mix of BM25 (plain keyword matching) and embeddings from
   Legal-Bert.
2. **Build a prompt** with those passages as input/output demonstrations,
   within a size budget so the context doesn't blow up.
3. **Ask Gemini** (flash-lite by default) for the labels, as structured JSON.
   The answer is validated, so labels outside the vocabulary get rejected.

Retrieval strategies:

- "hybrid": the plain version described above.
- "cascade": a cheaper, smarter version. It picks a variable number of
  examples depending on how much the neighbours agree, and if the neighbours
  are unanimous *and* that label has been reliable on the training set, it
  skips the LLM call altogether. It also adds regex "markers" (things like
  `Article 107`, `Case C-123/45`, `Advocate General`) that give a small bonus
  to examples with the same legal cues.

  The last idea is to put a small supervised classifier next to the LLM:
- Take the Legal-Bert embeddings we already compute for
  retrieval and train a logistic regression on top of them, one per task
  (element, type, scheme), using only the training folds.
- Its predictions (with their probabilities) can be used in a couple of ways:
  show them to the LLM in the prompt as a suggestion it can accept or
  overrule, or use them in the cascade gate, so that when it's very
  confident the LLM call is skipped.

## Running it


Classify something:

```bash
python rag_cli.py --classify "The General Court held that..." --task type
python rag_cli.py --rag-strategy cascade          # interactive: /classify, /type, /scheme
```


## How the evaluation is set up

- Tasks are evaluated separately: element, type, scheme.
- Passages are sampled from the held-out fold with a fixed seed, so runs are
  comparable.
- Scores are per-label and macro F1.
- The `results/` files keep every single prediction next to the gold label and
  the config used, so any number can be traced back.

## Notes

- The corpus and paper come from the DEMOSTHENES authors, see `LICENSE.txt`
  and the PDF for terms and citation.
