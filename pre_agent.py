# Preparazione dati per caricamento corpus e ricerca vettoriale in base a JSON ed embedding
import json
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from data_utils import (
    as_list,
    extract_annotation_text,
    extract_document_id,
    extract_document_name,
    get_document_payload,
)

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


def _fold_for(filename: str, crossvalfolds: Dict[str, str]) -> int:
    stem = Path(filename).stem
    match = re.search(r"(\d+)$", stem)
    key = match.group(1) if match else stem
    try:
        return int(crossvalfolds.get(key, 0))
    except (TypeError, ValueError):
        return 0

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


# Estrae l'anno dalla parte iniziale del provvedimento
def _extract_year(text: str) -> Optional[int]:
    if not text:
        return None
    head = text[:2500]
    matches = re.findall(r"\b(19\d{2}|20\d{2})\b", head)
    return int(matches[0]) if matches else None


# Estrae le parti dal testo (fallback)
def _extract_parties(text: str) -> List[str]:
    if not text:
        return []

    parties: List[str] = []

    role_pattern = re.compile(
        r"(?P<name>[A-Z][^\n,]{2,160}?)\s*,\s*,?\s*"
        r"(?:represented|acting as Agents|with an address for service)"
        r".{0,1200}?"
        r"(?P<role>appellant|applicant|intervener|defendant|respondent)"
        r"\b(?:\s+at\s+first\s+instance)?\s*,",
        re.IGNORECASE | re.DOTALL,
    )

    for match in role_pattern.finditer(text[:15000]):
        name = re.sub(r"\s+", " ", match.group("name")).strip(" ,")
        if name and len(name) < 160 and name not in parties:
            parties.append(name)

    if not parties:
        simple_pattern = re.compile(
            r"(?m)^\s*(?P<name>[A-Z][^,\n]{2,120})\s*,\s*"
            r"(?P<role>appellant|applicant|intervener|defendant|respondent)"
            r"(?:\s+at\s+first\s+instance)?\s*,?"
        )
        for match in simple_pattern.finditer(text[:15000]):
            name = re.sub(r"\s+", " ", match.group("name")).strip(" ,")
            if name and name not in parties:
                parties.append(name)

    return parties[:10]


# Estrae i giudici dal blocco 'composed of ... Judges'
def _extract_judges(text: str) -> List[str]:
    if not text:
        return []

    match = re.search(
        r"composed\s+of\s+(?P<names>.+?)\bJudges\b",
        text[:10000],
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return []

    block = re.sub(r"\s+", " ", match.group("names")).strip(" ,.")
    name_match = re.search(
        r"(?P<names>[A-Z](?:\.[A-Z])?\.\s*[A-Z][A-Za-zÀ-ÖØ-öø-ÿ.-]+.*)$",
        block,
    )
    if name_match:
        block = name_match.group("names")

    candidates = re.split(r",|\band\b", block, flags=re.IGNORECASE)
    judges: List[str] = []
    for candidate in candidates:
        candidate = re.sub(r"\s+", " ", candidate).strip(" .,-")
        if not candidate or len(candidate) > 80:
            continue
        if re.match(r"^[A-Z](?:\.[A-Z])?\.\s*[A-Z]", candidate):
            judges.append(candidate)

    result = []
    for judge in judges:
        if judge not in result:
            result.append(judge)
    return result[:30]


# Legge metadata strutturati o usa fallback sul testo
def infer_document_metadata(document_data):
    metadata = document_data.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}

    text = (
        document_data.get("plainText")
        or document_data.get("text")
        or document_data.get("content")
        or ""
    )

    judges = metadata.get("judges")
    if judges is None:
        judges = document_data.get("judges")
    parties = metadata.get("parties")
    if parties is None:
        parties = document_data.get("parties")
    year = metadata.get("year")
    if year is None:
        year = document_data.get("year")

    judges = as_list(judges)
    parties = as_list(parties)

    if not judges:
        judges = _extract_judges(text)
    if not parties:
        parties = _extract_parties(text)
    if year is None:
        year = _extract_year(text)

    return {
        "judges": judges,
        "parties": parties,
        "year": year,
    }


# Carica i JSON della cartella in un DataFrame unico
def load_dataset_from_folder(folder_path: str | Path) -> pd.DataFrame:
    folder = Path(folder_path).expanduser().resolve()
    if not folder.exists():
        raise FileNotFoundError(f"La cartella '{folder}' non esiste.")
    if not folder.is_dir():
        raise NotADirectoryError(f"'{folder}' non è una cartella.")

    records: List[Dict[str, Any]] = []

    for file_path in sorted(folder.glob("*.json")):
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            print(f"[WARN] {file_path.name}: {exc}", file=sys.stderr)
            continue

        document_data, annotations = get_document_payload(data)
        document_id = extract_document_id(document_data, file_path.stem)
        document_name = extract_document_name(document_data, file_path.stem)
        metadata = infer_document_metadata(document_data)

        for annotation in annotations:
            attrs = (
                annotation.get("attributes", {})
                if isinstance(annotation.get("attributes"), dict)
                else {}
            )

            annotation_name = annotation.get("name")
            annotation_id = (
                annotation.get("_id")
                or annotation.get("id")
                or attrs.get("ID")
                or ""
            )
            annotation_id = str(annotation_id)

            text = extract_annotation_text(annotation, document_data).strip()
            chain_match = re.match(r"^([A-Za-z]+)", annotation_id)
            chain = chain_match.group(1) if chain_match else None

            doc_id = str(annotation.get("document") or document_id)

            records.append(
                {
                    "file": file_path.name,
                    "split": _fold_for(file_path.name, CROSSVALFOLDS),
                    "doc_id": doc_id,
                    "id": annotation_id,
                    "chain": chain,
                    "judges": list(metadata["judges"]),
                    "parties": list(metadata["parties"]),
                    "year": metadata["year"],
                    "element": annotation_name,
                    "type": as_list(attrs.get("T")),
                    "schemes": as_list(attrs.get("S")),
                    "sup": as_list(attrs.get("SUP")),
                    "att": as_list(attrs.get("ATT")),
                    "text": text,
                    "start": annotation.get("start"),
                    "end": annotation.get("end"),
                    "document_name": document_name,
                }
            )

    columns = [
        "file", "split", "doc_id", "id", "chain", "judges", "parties", "year",
        "element", "type", "schemes", "sup", "att", "text",
        "start", "end", "document_name",
    ]

    df = pd.DataFrame(records, columns=columns)

    if not df.empty:
        df["doc_id"] = df["doc_id"].astype(str)
        df["document_name"] = df["document_name"].astype(str)
        df["text"] = df["text"].fillna("").astype(str)

    return df


class _FallbackEmbeddingModel:
    def encode(self, texts):
        return np.ones((len(texts), 1), dtype=float)


# Costruisce l'indice vettoriale con cache su disco
def build_vector_index(df, cache_dir=None):
    docs = df["text"].fillna("").astype(str).tolist() if not df.empty else []

    if not docs:
        model = _FallbackEmbeddingModel()
        return model, docs, np.empty((0, 1), dtype=float), False

    if SentenceTransformer is None or os.getenv("DEMOSTHENES_SEMANTIC", "1") == "0":
        model = _FallbackEmbeddingModel()
        embeddings = model.encode(docs)
        return model, docs, embeddings, False

    model_name = os.getenv("DEMOSTHENES_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    try:
        try:
            model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            model = SentenceTransformer(model_name)
        digest = hashlib.sha256(json.dumps(
            {"version": 1, "model": model_name, "texts": docs},
            ensure_ascii=False).encode("utf-8")).hexdigest()
        cache = Path(cache_dir) / (digest + ".npy") if cache_dir else None
        embeddings = None
        if cache and cache.exists():
            try:
                saved = np.load(cache, allow_pickle=False)
                if (saved.ndim == 2 and len(saved) == len(docs)
                        and saved.shape[1] == model.get_sentence_embedding_dimension()
                        and np.isfinite(saved).all()):
                    embeddings = saved
            except (OSError, ValueError):
                pass
        if embeddings is None:
            embeddings = np.asarray(model.encode(docs), dtype=np.float32)
            if cache:
                temporary = None
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npy",
                                                     delete=False) as handle:
                        temporary = Path(handle.name)
                        np.save(handle, embeddings, allow_pickle=False)
                    temporary.replace(cache)
                except OSError as exc:
                    print(f"[WARN] Cache embedding: {exc}", file=sys.stderr)
                finally:
                    if temporary and temporary.exists():
                        temporary.unlink()
    except Exception as exc:
        print(f"[WARN] Embedding non disponibili ({type(exc).__name__}); uso BM25.", file=sys.stderr)
        model = _FallbackEmbeddingModel()
        return model, docs, model.encode(docs), False
    return model, docs, embeddings, True


# Carica il dataset e prepara l'indice vettoriale
def prepare_agent_data(dataset_folder=None):
    if dataset_folder is None:
        dataset_folder = Path(__file__).resolve().parent / "demosthenes_updated_json"

    df = load_dataset_from_folder(dataset_folder)
    cache_dir = Path(os.getenv("DEMOSTHENES_CACHE_DIR",
                              str(Path(__file__).resolve().parent / ".rag_cache")))
    embedding_model, docs, embeddings, semantic_enabled = build_vector_index(df, cache_dir)
    return df, embedding_model, docs, embeddings, semantic_enabled
