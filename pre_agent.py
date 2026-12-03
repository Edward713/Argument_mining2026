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


def _document_view(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=["doc_id", "document_name", "judges", "parties", "year"])
    return (df[["doc_id", "document_name", "judges", "parties", "year"]]
            .groupby(["doc_id", "document_name"], dropna=False, sort=False)
            .first().reset_index())


def find_case_metadata(
    df: pd.DataFrame,
    case_query: str,
    max_results: int = 5,
):
    doc_df = _document_view(df)
    q = str(case_query or "").strip()
    if doc_df.empty or not q:
        return []

    doc_id = doc_df["doc_id"].astype(str)
    doc_name = doc_df["document_name"].astype(str)

    exact = doc_df[
        doc_id.str.casefold().eq(q.casefold())
        | doc_name.str.casefold().eq(q.casefold())
    ]
    if not exact.empty:
        return exact.head(max_results).to_dict(orient="records")

    partial = doc_df[
        doc_id.str.contains(re.escape(q), case=False, na=False)
        | doc_name.str.contains(re.escape(q), case=False, na=False)
    ]
    if not partial.empty:
        return partial.head(max_results).to_dict(orient="records")

    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", q.lower()) if len(t) > 2]
    if tokens:
        haystack = (doc_id + " " + doc_name).str.lower()
        token_mask = haystack.apply(lambda s: all(t in s for t in tokens))
        return doc_df[token_mask].head(max_results).to_dict(orient="records")

    return []


# Sentenze in cui compare il giudice indicato
def find_cases_by_judge(df: pd.DataFrame, judge_query: str, max_results: int = 50) -> List[Dict[str, Any]]:
    docs = _document_view(df)
    q = str(judge_query or "").strip().casefold()
    if docs.empty or not q:
        return []

    def contains_judge(value: Any) -> bool:
        return any(q in str(j).casefold() for j in as_list(value))

    return docs[docs["judges"].apply(contains_judge)].head(max(1, min(max_results, 100))).to_dict(orient="records")


# Cerca sentenze per argomento aggregando per documento
def search_cases_by_topic(query, df, embedding_model, docs, embeddings, top_k):
    if df is None or df.empty or not docs:
        return []
    query_tokens = [t for t in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", str(query).casefold()) if len(t) > 2]

    emb = np.asarray(embeddings, dtype=float)
    semantic_ok = emb.ndim >= 2 and len(emb) == len(df) and emb.shape[1] > 1
    if semantic_ok:
        q = np.asarray(embedding_model.encode([query]), dtype=float).reshape(1, -1)[0]
        qnorm = np.linalg.norm(q)
        if qnorm > 0:
            norms = np.linalg.norm(emb, axis=1)
            scores = (emb @ q) / np.maximum(norms * qnorm, 1e-12)
        else:
            scores = np.zeros(len(df))
    else:
        scores = []
        for value in df["text"].fillna("").astype(str):
            tokens = set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", value.casefold()))
            scores.append(sum(1 for token in query_tokens if token in tokens) / max(1, len(query_tokens)))
        scores = np.asarray(scores, dtype=float)

    work = df[["doc_id", "document_name", "judges", "parties", "year", "text"]].copy()
    work["_score"] = scores
    rows = []
    for (doc_id, document_name), group in work.groupby(["doc_id", "document_name"], dropna=False, sort=False):
        best = group.loc[group["_score"].idxmax()]
        rows.append({
            "doc_id": doc_id, "document_name": document_name,
            "judges": as_list(best["judges"]), "parties": as_list(best["parties"]),
            "year": best["year"], "score": float(best["_score"]), "evidence": str(best["text"]),
        })
    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows[:max(1, min(top_k, 50))]


def semantic_search(
    query: str,
    embedding_model,
    docs: List[str],
    embeddings,
    top_k: int = 3,
):
    if not docs:
        return []

    query_emb = np.asarray(embedding_model.encode([query]), dtype=float)
    emb = np.asarray(embeddings, dtype=float)

    if emb.ndim == 1:
        emb = emb.reshape(-1, 1)
    if query_emb.ndim == 1:
        query_emb = query_emb.reshape(1, -1)

    if len(emb) != len(docs):
        raise ValueError(
            f"Indice incoerente: {len(emb)} embeddings per {len(docs)} documenti."
        )

    query_norm = np.linalg.norm(query_emb[0])
    emb_norm = np.linalg.norm(emb, axis=1)

    if query_norm == 0:
        return []

    denom = np.maximum(emb_norm * query_norm, 1e-12)
    sims = (emb @ query_emb[0]) / denom

    top_indices = np.argsort(sims)[::-1][: max(1, top_k)]
    return [docs[int(i)] for i in top_indices if 0 <= int(i) < len(docs)]


# Carica il dataset e prepara l'indice vettoriale
def prepare_agent_data(dataset_folder=None):
    if dataset_folder is None:
        dataset_folder = Path(__file__).resolve().parent / "demosthenes_updated_json"

    df = load_dataset_from_folder(dataset_folder)
    cache_dir = Path(os.getenv("DEMOSTHENES_CACHE_DIR",
                              str(Path(__file__).resolve().parent / ".rag_cache")))
    embedding_model, docs, embeddings, semantic_enabled = build_vector_index(df, cache_dir)
    return df, embedding_model, docs, embeddings, semantic_enabled
