import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import _as_list, extract_annotation_text, get_document_payload

from sentence_transformers import SentenceTransformer
#SentenceTransformer = None


def load_dataset_from_folder(folder_path):
    """Carica il dataset JSON aggiornato e lo trasforma in un DataFrame utilizzabile dall'agente."""
    records = []
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"La cartella '{folder_path}' non esiste.")

    json_files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".json"])
    print(f"Trovati {len(json_files)} file JSON in '{folder_path}'.")

    for file_path in json_files:
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            print(f"Impossibile leggere {file_path.name}: {exc}")
            continue

        document_data, annotations = get_document_payload(data)

        document_id = None
        document_name = file_path.stem
        if isinstance(document_data, dict):
            document_id = document_data.get("_id") or document_data.get("id") or document_data.get("name")
            document_name = document_data.get("name") or file_path.stem

        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue

            annotation_name = annotation.get("name")
            annotation_id = annotation.get("_id") or annotation.get("id") or annotation.get("attributes", {}).get("ID") or ""
            attrs = annotation.get("attributes", {}) if isinstance(annotation.get("attributes"), dict) else {}

            prem_type = _as_list(attrs.get("T", []))
            schemes = _as_list(attrs.get("S", []))
            sup_rel = _as_list(attrs.get("SUP", []))
            att_rel = _as_list(attrs.get("ATT", []))

            text = annotation.get("text") or annotation.get("content") or extract_annotation_text(annotation, data)
            chain = "".join(char for char in str(annotation_id) if char.isalpha()) if annotation_id else None

            metadata = {}
            if isinstance(document_data, dict):
                metadata = document_data.get("metadata", {}) or {}
            judges = metadata.get("judges", []) or document_data.get("judges", []) or []
            parties = metadata.get("parties", []) or document_data.get("parties", []) or []
            year = metadata.get("year", None) or document_data.get("year", None)

            records.append({
                "file": file_path.name,
                "doc_id": annotation.get("document") or document_id or file_path.stem,
                "id": annotation_id,
                "chain": chain,
                "judges": judges,
                "parties": parties,
                "year": year,
                "element": annotation_name,
                "type": prem_type,
                "schemes": schemes,
                "sup": sup_rel,
                "att": att_rel,
                "text": text,
                "start": annotation.get("start"),
                "end": annotation.get("end"),
                "document_name": document_name,
            })

    return pd.DataFrame(records)


def build_vector_index(df):
    """Crea l'indice vettoriale (Knowledge Base) per la ricerca semantica per argomento."""
    print("\n[Inizializzazione Tool] Calcolo embeddings per ricerca semantica...")
    docs = df['text'].fillna("").astype(str).tolist()

    if SentenceTransformer is None:
        class _FallbackEmbeddingModel:
            def encode(self, texts):
                return np.zeros((len(texts), 1), dtype=float)

        embedding_model = _FallbackEmbeddingModel()
    else:
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = embedding_model.encode(docs)
    return embedding_model, docs, embeddings


def semantic_search(query, embedding_model, docs, embeddings, top_k=3):
    """Trova le frasi/sentenze più pertinenti per argomento (es. 'esenzione fiscale')."""
    if not docs:
        return []

    query_emb = np.asarray(embedding_model.encode([query]), dtype=float)
    embeddings_arr = np.asarray(embeddings, dtype=float)
    if embeddings_arr.ndim == 1:
        embeddings_arr = embeddings_arr.reshape(-1, 1)
    if query_emb.ndim == 1:
        query_emb = query_emb.reshape(1, -1)

    query_norm = np.linalg.norm(query_emb, axis=1)
    emb_norm = np.linalg.norm(embeddings_arr, axis=1)
    sims = (embeddings_arr @ query_emb.T).flatten() / np.maximum(emb_norm * query_norm[0], 1e-12)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [docs[i] for i in top_indices]



def legal_agent(query, df, embedding_model, docs, embeddings):
    """
    Router intelligente: decide come estrarre il contesto in base alla domanda dell'utente.
    """
    query_lower = query.lower()
    context = ""

    print(f"\n[Elaborazione query]: '{query}'")

    # 1. STRUTTURA: Estrazione di premesse / catene specifiche
    if "premesse" in query_lower and "catena" in query_lower:
        chain_candidates = [word for word in query.split() if len(word) == 1 and word.isupper()]
        if not chain_candidates:
            chain_candidates = re.findall(r"[A-Za-z]", query)
        if chain_candidates:
            chain = chain_candidates[0]
            results = df[(df['chain'] == chain) & (df['element'] == 'prem')]
            context = "\n".join(results['text'].tolist())
            print(f"-> Trovate {len(results)} premesse per la catena {chain}")

    # 2. RELAZIONI: Trovare premesse che supportano/attaccano un nodo specifico (es. "C3")
    elif "supportano" in query_lower or "attaccano" in query_lower:
        target_ids = re.findall(r"[A-Za-z]+\d*", query)
        if target_ids:
            target_id = target_ids[0]
            col = 'sup' if "supportano" in query_lower else 'att'
            results = df[df[col].apply(lambda x: target_id in _as_list(x))]
            context = "\n".join(results['text'].tolist())
            print(f"-> Trovate {len(results)} relazioni per il nodo {target_id}")

    # 3. METADATI: Ricerca Giudici o Parti
    elif "giudice" in query_lower or "giudici" in query_lower:
        metadata_summary = df[['doc_id', 'judges']].drop_duplicates().to_string()
        context = metadata_summary
        print("-> Estrazione metadati giudici dal DataFrame.")

    # 4. CROSS-DOCUMENT: Ricerca per Argomento Semantico (es. "esenzione fiscale")
    else:
        results = semantic_search(query, embedding_model, docs, embeddings)
        context = "\n".join(results)
        print("-> Esecuzione ricerca vettoriale (RAG semantico).")

    if not context.strip():
        return "Non ho trovato informazioni rilevanti nel database per rispondere."

    return None


def prepare_agent_data(dataset_folder=None):
    """Carica il dataset aggiornato e prepara l'indice vettoriale."""
    if dataset_folder is None:
        dataset_folder = Path(__file__).resolve().parent / "demosthenes_updated_json"

    df = load_dataset_from_folder(str(dataset_folder))
    embedding_model, docs, embeddings = build_vector_index(df)
    return df, embedding_model, docs, embeddings
