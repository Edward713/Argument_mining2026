# Markers per bonus categoria scheme in base a pattern matching
import re

import numpy as np


# Markers e peso per ogni label di scheme
SCHEME_MARKERS = {
    "Rule": (1.2, [r"Article \d+", r"Treaty", r"Regulation", r"Directive",
                   r"provides that", r"shall be", r"prohibited", r"laid down",
                   r"\bTFEU\b", r"\bEC\b", r"Regulation No", r"under Article",
                   r"Rules of Procedure", r"Statute of the Court"]),
    "Prec": (1.4, [r"Case [C\-T]\-?\d+", r"ECR", r"settled case-law",
                   r"consistent case-law", r"The Court has held that",
                   r"v Commission", r"paragraph \d+"]),
    "Itpr": (1.1, [r"It follows that", r"deduces from this", r"In light of",
                   r"consequently", r"purpose of that", r"undermined if"]),
    "Princ": (1.3, [r"general .* principle of", r"fundamental requirement of",
                    r"equal treatment", r"legal certainty",
                    r"legitimate expectation"]),
    "Class": (1.2, [r"(?:first|second|third) condition", r"criteria required",
                    r"distinct areas", r"directly concerned",
                    r"individually concerned",
                    r"there must be an intervention", r"intervention must be",
                    r"must distort or threaten"]),
    "Aut": (1.4, [r"Advocate General", r"(?:his|her) Opinion",
                  r"points? \d+ of (?:his|her)"]),
}
MARKERS = {"scheme": SCHEME_MARKERS}

# Normalizza trattini presenti nelle sentenze
_HYPHENS = re.compile("[‐-―]")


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
