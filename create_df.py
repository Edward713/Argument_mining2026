import json
import os
import re
import string
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from data_utils import get_document_payload, extract_plain_text


try:
    from nltk.corpus import stopwords
except ImportError:
    stopwords = None


def remove_stopwords(text, language="english"):
    """
    Rimuove punteggiatura e stopword
    """
    text = "" if text is None else str(text)

    no_punctuation = "".join(
        char for char in text if char not in string.punctuation
    )

    words = no_punctuation.split()

    if stopwords is None:
        return " ".join(words)

    try:
        stpword = set(stopwords.words(language))
    except LookupError:
        return " ".join(words)

    return " ".join(
        word for word in words if word.lower() not in stpword
    )


def uniform(value):
    """Normalizza attributi multi-valore."""
    if value is None:
        return np.nan
    if isinstance(value, str):
        if "|" in value:
            return sorted(x.strip() for x in value.split("|") if x.strip())
        return value
    if isinstance(value, list):
        return sorted(value)
    return value


def clean(text, language="english"):
    text = "" if text is None else str(text)

    text = re.sub(r"\.\.\.", " ", text)
    text = re.sub(r"(\d+)\.(\d+)", r"\1\2", text)
    text = re.sub(r"(\d+)\.(\d+)\.?", r"\1\2", text)
    text = re.sub(r"(\w)\.(\w)\.(\w)\.(\w)\.", r"\1\2\3\4", text)
    text = re.sub(r"(\w)\.(\w)\.(\w)\.", r"\1\2\3", text)
    text = re.sub(r"(\w)\.(\w)\.", r"\1\2", text)
    text = re.sub(r"(\W)(\w)\.", r"\1\2", text)
    text = re.sub(r"(\W)No\.", r"\1No", text)
    text = re.sub(r"(\W)Dr\.", r"\1Dr", text)
    text = re.sub(r"(\W)seq\.", r"\1seq", text)
    text = text.replace("andamp;", "")

    for _ in range(6):
        text = re.sub(r"\(([^)]*);(.*)\)", r"(\1\2)", text)

    text = re.sub(r":(\n)+“(\d)*(\s)*", ': “', text, flags=re.MULTILINE)
    text = re.sub(r":(\n)+‘(\d)*(\s)*", ": ‘", text, flags=re.MULTILINE)

    return text


def _fold_for(filename: str, crossvalfolds: Dict[str, str]) -> int:
    """
    Ricava il numero documento da nomi come english_1000.json.
    """
    stem = Path(filename).stem
    match = re.search(r"(\d+)$", stem)
    key = match.group(1) if match else stem

    try:
        return int(crossvalfolds.get(key, 0))
    except (TypeError, ValueError):
        return 0


def _iter_json(path):
    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"La cartella '{folder}' non esiste.")

    for file_path in sorted(folder.glob("*.json")):
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        document_data, annotations = get_document_payload(data)
        yield file_path, document_data, annotations


def create_df_annotations(path, crossvalfolds=None, output_path=None):
    crossvalfolds = crossvalfolds or {}
    temp = []

    for file_path, document_data, annotations in _iter_json(path):
        document = (
            document_data.get("name")
            or document_data.get("title")
            or file_path.stem
        )
        plain_text = extract_plain_text(document_data)

        for annotation in annotations:
            if annotation.get("name") not in ("conc", "prem"):
                continue

            attrs = annotation.get("attributes", {})
            attrs = attrs if isinstance(attrs, dict) else {}

            start = int(annotation.get("start", 0) or 0)
            end = int(annotation.get("end", 0) or 0)
            text = plain_text[start:end]

            text = clean(text, "english")
            text = text.lstrip("‘’'\n0123456789.-–…;;) ")
            text = text.rstrip("‘’'\n.;; ")

            temp.append(
                [
                    document,
                    _fold_for(file_path.name, crossvalfolds),
                    annotation.get("name"),
                    annotation.get("_id")
                    or annotation.get("id")
                    or attrs.get("ID"),
                    text,
                    uniform(attrs.get("T")),
                    uniform(attrs.get("S")),
                ]
            )

    df = pd.DataFrame(
        temp,
        columns=["Document", "Split", "Name", "Id", "Text", "Type", "Scheme"],
    )

    if not df.empty:
        df["Text"] = df["Text"].apply(remove_stopwords)

    output = Path(output_path) if output_path else Path("df_annotations.pkl")
    df.to_pickle(output)
    return df


def create_df_all_sentences(path, crossvalfolds=None, output_path=None):
    crossvalfolds = crossvalfolds or {}
    temp = []

    for file_path, document_data, annotations in _iter_json(path):
        document = (
            document_data.get("_id")
            or document_data.get("id")
            or document_data.get("name")
            or file_path.stem
        )

        plain_text = clean(extract_plain_text(document_data), "english")

        sentences = re.split(r"[.;\n]", plain_text)
        sentences = [
            item.lstrip("‘’'\n\t0123456789.-–…;)")
            .rstrip("‘’'\n\t.; ")
            for item in sentences
        ]
        sentences = [item for item in sentences if len(item) > 5]

        split = _fold_for(file_path.name, crossvalfolds)

        for annotation in annotations:
            if annotation.get("name") not in ("conc", "prem"):
                continue

            start = int(annotation.get("start", 0) or 0)
            end = int(annotation.get("end", 0) or 0)

            original_text = extract_plain_text(document_data)
            text = clean(original_text[start:end], "english")
            text = text.lstrip("‘’'\n\t0123456789.-–…;)")
            text = text.rstrip("‘’'\n\t.; ")

            if text in sentences:
                sentences.remove(text)

            temp.append([document, split, annotation.get("name"), text])

        for sentence in sentences:
            temp.append([document, split, "void", sentence])

    df = pd.DataFrame(temp, columns=["Document", "Split", "Name", "Text"])

    if not df.empty:
        df["Text"] = df["Text"].apply(remove_stopwords)

    output = Path(output_path) if output_path else Path("df_sentences.pkl")
    df.to_pickle(output)
    return df

CROSSVALFOLDS = {
    "1000": "1", "1001": "1", "1002": "1",
    "1003": "2", "1004": "2", "1005": "2",
    "1006": "3", "1007": "3", "1008": "3",
    "1009": "4", "1010": "4", "1011": "4",
    "1012": "5", "1013": "5", "1014": "5",
    "1015": "3", "1016": "1", "1017": "1",
    "1018": "1", "1019": "1", "1020": "1",
    "1021": "2", "1022": "2", "1023": "2",
    "1024": "2", "1025": "5", "1026": "5",
    "1027": "3", "1028": "3", "1029": "3",
    "1030": "4", "1031": "4", "1032": "4",
    "1033": "4", "1034": "4", "1035": "2",
    "1036": "3", "1037": "5", "1038": "5",
    "1039": "5",
}


if __name__ == "__main__":
    dataset_dir = Path(__file__).resolve().parent / "demosthenes_updated_json"

    create_df_annotations(
        dataset_dir,
        crossvalfolds=CROSSVALFOLDS,
        output_path=Path(__file__).resolve().parent / "df_annotations.pkl",
    )

    create_df_all_sentences(
        dataset_dir,
        crossvalfolds=CROSSVALFOLDS,
        output_path=Path(__file__).resolve().parent / "df_sentences.pkl",
    )

    print("DataFrame creati correttamente.")
