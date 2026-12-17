# Markers per bonus categoria scheme in base a pattern matching
import re

import numpy as np


# Markers per type: riferimenti al caso concreto (fatti) contro norme, precedenti e AG (diritto)
TYPE_MARKERS = {
    "Caso": (1.3, [r"judgment under appeal", r"decision at issue", r"contested decision",
                   r"measure at issue", r"the appellant", r"the applicant", r"present case",
                   r"(?:General Court|Court of First Instance)\s+(?:held|found|stated|considered"
                   r"|concluded|noted|observed|emphasised|rejected|erred|did not|was|correctly"
                   r"|rightly)",
                   r"Commission\s+(?:relied|found|took|adopted|stated|considered|concluded|argued)",
                   r"submits|contends|claims|argues|maintains|alleg"]),
    "Tribunale": (1.0, [r"General Court", r"Court of First Instance"]),
    "Norma": (1.0, [r"Article \d+", r"\bTFEU\b", r"\bTreat(?:y|ies)\b", r"Regulation",
                    r"Directive"]),
    "Precedente": (1.2, [r"Case [C\-T]\-?\d+", r"\b[CT]-\d+/\d+", r"EU:C:\d{4}", r"\bECR\b",
                         r"case-law", r"the Court has (?:held|ruled|stated)",
                         r"judgment of \d{1,2} \w+ \d{4}"]),
    "AG": (1.2, [r"Advocate General"]),
    "Regola": (0.8, [r"\bmust\b", r"\bshall\b", r"it is necessary", r"concept of",
                     r"within the meaning of"]),
}
# Marcatori ripuliti per scheme (alta precisione su Aut/Rule/Prec)
SCHEME_MARKERS_V2 = {
    "Rule": (1.4, [
        r"\bArticles?\s+\d+",
        r"\b(?:EC|FEU|ECSC|EEC)\s+Treaty\b",
        r"\bTreaty\b",
        r"\bRegulations?\s+(?:\([A-Z,]+\)\s+)?No\.?\s*\d+",
        r"\bRegulation\s+\d+/\d+",
        r"\bthat\s+regulation\b",
        r"\bDirective\s+\d+/\d+",
        r"\bTFEU\b",
        r"\b\d+(?:\(\d+\))?\s+EC\b",
        r"\b\d+(?:\([a-z0-9]+\))?\s+CS\b",
        r"\bRules of Procedure\b",
        r"\bStatute of the Court\b",
        r"\bSteel Aid Code\b",
        r"\bunder Article\b",
        r"\brecital\s+\d+\b",
    ]),
    "Prec": (1.4, [
        r"\bCase\s+[CT]-?\d+/\d+",
        r"\bJoined Cases\s+[CT]-?\d+/\d+",
        r"\b[CT]-\d+/\d+\b",
        r"\bEU:[CT]:\d{4}:\d+\b",
        r"\bECR\b",
        r"\b(?:settled|consistent|established|well-established)\s+case-law\b",
        r"\bfrom\s+(?:the\s+(?:Court[’']s\s+)?|that\s+)case-law\b",
        r"\baccording\s+to\s+(?:the\s+)?case-law\b",
        r"\b(?:the\s+Court|Court\s+of\s+Justice)\s+has\s+(?:consistently|repeatedly|already|also|previously|expressly|merely)?\s*(?:held|ruled|stated|found|pointed out|observed|acknowledged|emphasised|recalled)\b",
        r"\b(?:judgment|order)\s+of\s+\d{1,2}\s+[A-Z][a-z]+\s+\d{4}\b",
        r"\bv\s+(?:Commission|Council|Parliament|Germany|France|Italy|Spain|Belgium|Portugal|Ireland|Greece|Netherlands|United Kingdom)\b",
        r"\bin\s+that\s+judgment\b",
        r"\bparagraphs?\s+\d+(?:\s*(?:to|and)\s*\d+)?\s+of\s+that\s+judgment\b",
        r"\bsee(?:,\s*(?:inter alia|in particular|to that effect|also))?,\s*(?:judgment|order|Case|Joined Cases)",
    ]),
    "Aut": (1.5, [
        r"points?\s+\d+(?:\s*(?:,|and|to)\s*\d+)*\s+of\s+(?:his|her)\s+Opinion",
        r"(?:as|which)\s+(?:also\s+)?(?:the\s+)?Advocate General\s+(?:has\s+)?(?:observed|noted|stated|pointed out|argues|explained|emphasised|found|indicated|considered)",
        r"(?:observed|noted|stated|pointed out|explained|emphasised)\s*(?:,\s*in\s+(?:essence|substance)\s*,)?\s+by\s+the\s+Advocate General",
        r"Advocate General\s+(?:observed|noted|stated|pointed out|argues|explained|emphasised)",
    ]),
    "Class": (1.1, [
        r"there must be an intervention",
        r"intervention must be",
        r"must distort or threaten",
        r"within the meaning of that provision it is necessary",
        r"in order for .{1,40} to be (?:classified|categorised|regarded) as",
        r"constitutes? (?:State aid|an economic activity|a selective advantage)",
        r"four conditions",
        r"cumulative conditions",
    ]),
    "Princ": (0.9, [
        r"in the light of the principles? of",
        r"principle of (?:proportionality|equal treatment|legal certainty|protection of legitimate expectations|sound administration)",
    ]),
}


TYPE_PROMPT_CUES = {
    "Riporto_Tribunale": [
        r"(?:General Court|Court of First Instance).{0,60}(?:held|found|stated|considered|concluded|noted|observed|emphasised|pointed out|recalled|rejected|erred|dismissed|took the view|did not err|was entitled|rightly|correctly)",
        r"(?:judgment|order)\s+under\s+appeal",
    ],
    "Caso_Commissione_Parti": TYPE_MARKERS["Caso"][1],
    "Norma_UE": SCHEME_MARKERS_V2["Rule"][1],
    "Precedente_Corte": SCHEME_MARKERS_V2["Prec"][1],
    "Avvocato_Generale": [r"\bAdvocate General\b", r"\b(?:his|her) Opinion\b"],
}

# v3: marcatori Class estesi (usati solo dal filtro post-LLM e dai detected_cues delle modalità *_v3,
# per non cambiare retrieval e label gate delle modalità già valutate)
CLASS_CUES_V3 = SCHEME_MARKERS_V2["Class"][1] + [
    r"cumulative (?:conditions|criteria)",
    r"there must,?\s+(?:first|second|third|fourth),?\s+be",
    r"\bfor .{1,60} to be (?:classified|categorised|characterised|regarded) as",
]

# _ci (bm25_legalbert_best_v3_votes_en_ci): marcatori Class estesi alle forme dei test enumerati
# (condizioni dell'aiuto di Stato, "is of general application if", "directly concerned"...).
# Sul corpus: recall sui Class gold 0.43 -> 0.68 a parità di precisione (0.64).
CLASS_CUES_CI = CLASS_CUES_V3 + [
    r"\b(?:first|second|third|fourth|firstly|secondly|thirdly|fourthly)\b,?\s+(?:it|the intervention|that intervention|the measure|that measure|there)\s+must",
    r"liable to affect trade between (?:the )?Member States",
    r"distort or threaten to distort competition",
    r"confer an? (?:selective )?advantage",
    r"intervention by the State or through State resources",
    r"\bsets? out (?:four|three|two|the) conditions",
    r"\bis of general application if\b",
    r"for (?:a person|an individual|it|that measure|a measure) to be (?:directly|individually) concerned",
    r"\bclassification as .{0,15}aid.{0,40} requires",
    r"\ball (?:the|those) conditions (?:set out|laid down|are (?:met|fulfilled|satisfied))",
]

# _rescue (bm25_legalbert_best_v3_votes_en_ci_rescue): metodi di interpretazione espliciti della Corte
# (letterale: wording/limbs; sistematico: una norma letta insieme o alla luce di un'altra; storico: lavori
# preparatori). Con una fonte bloccata dal gate (Rule/Prec/Aut) l'LLM omette spesso Itpr: se uno di questi
# marcatori compare, la modalità _rescue aggiunge Itpr. Sui passaggi con fonte bloccata dei fold tenuti fuori,
# esclusi i 95 usati per l'analisi degli errori, Itpr è presente nel 64% dei casi in cui scatta (base: 20%).
ITPR_METHOD_CUES = [
    r"read (?:in conjunction|together) with",
    r"in conjunction with",
    r"read in the light of",
    r"legislative history|origin of the provision|drafting history|travaux pr[ée]paratoires",
    r"\bwording\b",
    r"\blimbs?\b",
]

_HYPHENS = re.compile("[‐-―]")


def _compile_union(patterns):
    return re.compile("|".join("(?:%s)" % p for p in patterns), re.IGNORECASE)


_SCHEME_V2_COMPILED = {k: _compile_union(v[1]) for k, v in SCHEME_MARKERS_V2.items()}
_TYPE_PROMPT_COMPILED = {k: _compile_union(v) for k, v in TYPE_PROMPT_CUES.items()}
_CLASS_V3 = _compile_union(CLASS_CUES_V3)
_CLASS_CI = _compile_union(CLASS_CUES_CI)
_ITPR_METHOD = _compile_union(ITPR_METHOD_CUES)


def class_cue(text):
    return bool(_CLASS_V3.search(_HYPHENS.sub("-", str(text))))


def class_cue_ci(text):
    return bool(_CLASS_CI.search(_HYPHENS.sub("-", str(text))))


def itpr_method_cue(text):
    return bool(_ITPR_METHOD.search(_HYPHENS.sub("-", str(text))))


def detect_prompt_cues(task, text, v3=False, class_ci=False):
    clean = _HYPHENS.sub("-", str(text))
    if task == "scheme":
        class_rx = _CLASS_CI if class_ci else _CLASS_V3
        return [name for name, rx in _SCHEME_V2_COMPILED.items()
                if (class_rx if (v3 or class_ci) and name == "Class" else rx).search(clean)]
    if task == "type":
        return [name for name, rx in _TYPE_PROMPT_COMPILED.items() if rx.search(clean)]
    return []


class MarkerIndex:
    def __init__(self, table, texts):
        self.categories = list(table)
        self.weights = np.array([float(table[c][0]) for c in self.categories])
        if (self.weights <= 0).any():
            raise ValueError("I pesi delle categorie di marcatori devono essere positivi.")
        self._patterns = [re.compile("|".join("(?:%s)" % p for p in table[c][1]),
                                     re.IGNORECASE) for c in self.categories]
        self.matrix = np.array([self.signature(text) for text in texts],
                               dtype=bool).reshape(len(texts), len(self.categories))

    def signature(self, text):
        text = _HYPHENS.sub("-", str(text))
        return np.array([bool(p.search(text)) for p in self._patterns], dtype=bool)

    def names(self, signature):
        return [c for c, fired in zip(self.categories, signature) if fired]

    def overlap(self, signature, rows):
        matrix = self.matrix[rows]
        shared = (matrix & signature) @ self.weights
        either = (matrix | signature) @ self.weights
        return np.where(either > 0, shared / np.maximum(either, 1e-12), 1.0)
