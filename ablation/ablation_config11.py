# Ablation study di config11: config9 finale (senza gate per etichetta, con indizi e filtro su Class) + i testi
# degli esempi mostrati al modello. Il braccio demos è attivo (i testi degli esempi sono mostrati al modello).
import argparse
import asyncio
import json
import sys
from pathlib import Path

# La cartella principale del progetto va nel percorso dei moduli: così lo script funziona sia come
# "python ablation/<script>.py" sia come "python -m ablation.<script>" dalla cartella principale.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ablation.ablation_nolabelgate as N   # applica già la base senza gate per etichetta e il braccio demos

A = N.A
N.DEFAULT_OUTPUT = A.BASE_DIR / "results" / "ablation_config11.jsonl"
A.DEFAULT_OUTPUT = N.DEFAULT_OUTPUT

# Base = config11: base di ablation_nolabelgate.py + testi degli esempi
A.FULL = dict(A.FULL, demos=True)
A.ARMS = {
    "base": ({}, "riferimento", "config11: senza gate per etichetta, indizi, filtro su Class, testi degli esempi"),
    "no_demos": ({"demos": False}, "prompt",
                 "niente testi degli esempi (= config9 finale; importabile con import-arm, 0 API)"),
    "no_neighbour_labels": ({"neighbour_labels": False}, "prompt",
                            "niente voti dei vicini: restano solo i testi degli esempi"),
    "no_cues": ({"cues": False}, "prompt", "niente detected_cues"),
    "no_codebook": ({"codebook": False}, "prompt", "niente definizioni delle etichette"),
    "no_reasoning_cue": ({"reasoning_cue": False}, "prompt",
                         "il modello non scrive il campo cue prima delle etichette"),
    "no_retrieval_markers": ({"retrieval_markers": False}, "retrieval",
                             "niente bonus dei marcatori nel ranking dei vicini (cambiano anche gli esempi mostrati)"),
    "no_gate": ({"gate": False}, "gate",
                "niente risposta diretta per accordo dei vicini: anche quei passaggi vanno al LLM"),
    "no_class_filter": ({"class_cue_filter": False}, "post-processing",
                        "uscita del LLM senza filtro su Class (0 API: ricalcolato dalla base con derive)"),
    "esempi_fissi": ({"adaptive": False}, "retrieval",
                     "sempre 5 vicini invece della selezione adattiva 3-5 (cambiano voti e testi mostrati)"),
    "solo_bm25": ({"dense": False}, "retrieval",
                  "solo ricerca lessicale BM25 (niente Legal-BERT): cambiano voti e testi mostrati"),
    "solo_legalbert": ({"bm25": False}, "retrieval",
                       "solo ricerca semantica Legal-BERT (niente BM25): cambiano voti e testi mostrati"),
    "partenza": ({"codebook": False, "cues": False, "reasoning_cue": False, "neighbour_labels": False,
                  "class_cue_filter": False, "batch_size": 1}, "riferimento",
                 "prima versione: retrieval ibrido con marcatori e testi degli esempi, un passaggio per chiamata, "
                 "senza codebook, indizi, micro-ragionamento, voti dei vicini e filtro su Class"),
}


def cmd_import_arm(args):
    """Copia come braccio --as i record di un braccio già eseguito con la stessa configurazione (0 API)."""
    if args.target not in A.ARMS:
        raise SystemExit(f"Braccio sconosciuto: {args.target}")
    sig = A.signature(A.arm_flags(args.target))
    existing = {(r["arm"], r["task"], r["key"]) for r in N.read(args.output)}
    n = skipped = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as h:
        for r in N.read(args.input):
            if r.get("arm") != args.source_arm or r.get("status") != "ok":
                continue
            if args.model and r.get("model") != args.model:
                skipped += 1
                continue
            if (args.target, r["task"], r["key"]) in existing:
                continue
            h.write(json.dumps(dict(r, arm=args.target, flags=sig,
                                    derived_from=f"{args.input.name}:{args.source_arm}"), ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} record copiati come {args.target} da {args.input} ({args.source_arm})"
          + (f", {skipped} saltati perché di un altro modello" if skipped else ""), file=sys.stderr)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "run":
        # stesso comando run di ablation_config9.py, con la base di config11 e il file di output di default nuovo
        if "--output" not in argv:
            argv = argv + ["--output", str(N.DEFAULT_OUTPUT)]
        args = A.parse_args(argv)
        A.load_env()
        asyncio.run(A.run_arms(args))
        return
    if argv and argv[0] == "import-arm":
        p = argparse.ArgumentParser(description="Copia un braccio già eseguito (0 API)")
        p.add_argument("command")
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--source-arm", required=True)
        p.add_argument("--as", dest="target", required=True)
        p.add_argument("--model", default=None, help="copia solo i record di questo modello")
        p.add_argument("--output", type=Path, default=N.DEFAULT_OUTPUT)
        cmd_import_arm(p.parse_args(argv))
        return
    N.main(argv)   # list, derive, report (import-base: usa import-arm --as base)


if __name__ == "__main__":
    main()
