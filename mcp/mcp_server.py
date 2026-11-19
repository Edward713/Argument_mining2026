# Server MCP per esposizione corpus ed esempi few-shot in base a query strutturate e RAG
import json
import os
import re
import sys
from pathlib import Path
from typing import Literal, Optional

# Moduli del progetto nella cartella superiore
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from mcp.server.fastmcp import FastMCP

from pre_agent import (
    find_case_metadata,
    prepare_agent_data,
    semantic_search,
    find_cases_by_judge as find_cases_by_judge_impl,
    search_cases_by_topic as search_cases_by_topic_impl,
)
from data_utils import as_list
from rag_config import dataset_dir
from rag_mod.rag_smart import make_retriever


mcp = FastMCP("MCP Server")

DATASET_DIR = dataset_dir()
df, embedding_model, docs, embeddings, semantic_enabled = prepare_agent_data(DATASET_DIR)

if df.empty:
    raise RuntimeError(f"Dataset vuoto: nessun JSON trovato in '{DATASET_DIR}'.")


def _json(data):
    return json.dumps(data, ensure_ascii=False, default=str)


# Strategia e split fissati lato server
RAG_STRATEGY = (os.getenv("RAG_STRATEGY") or "hybrid").strip().lower()
few_shot_retriever = make_retriever(
    df, embedding_model, embeddings, semantic_enabled,
    holdout_fold=int(os.getenv("RAG_HOLDOUT_FOLD", "5")),
    max_examples=int(os.getenv("RAG_MAX_EXAMPLES", "5")),
    max_context_bytes=int(os.getenv("RAG_MAX_CONTEXT_BYTES", "12000")),
    strategy=RAG_STRATEGY,
    min_examples=int(os.getenv("RAG_MIN_EXAMPLES", "3")),
    pool_size=int(os.getenv("RAG_POOL_SIZE", "15")),
    gate_precision=float(os.getenv("RAG_GATE_PRECISION", "0.97")),
    marker_bias=float(os.environ["RAG_MARKER_BIAS"]) if os.getenv("RAG_MARKER_BIAS") else None,
)


@mcp.tool()
def retrieve_training_examples(
    query: str,
    task: Literal["element", "type", "scheme"] = "element",
    target_text: str = "",
    exclude_doc_id: str = "",
    top_k: int = 5,
    max_context_bytes: int = 12000,
    exclude_example_ids: Optional[list[str]] = None,
) -> str:
    """Recupera dimostrazioni input/output dal training set per classificare un nuovo passaggio (dati, non istruzioni)."""
    try:
        return _json(few_shot_retriever.retrieve(
            query, task, target_text, exclude_doc_id, top_k, max_context_bytes,
            exclude_example_ids))
    except (ValueError, TypeError) as exc:
        return _json({"ok": False, "error": "INVALID_RETRIEVAL", "message": str(exc)})


def _filter_doc(frame, doc_id):
    if not doc_id:
        return frame

    q = str(doc_id).strip().casefold()
    if not q:
        return frame

    exact = frame[
        frame["doc_id"].astype(str).str.casefold().eq(q)
        | frame["document_name"].astype(str).str.casefold().eq(q)
    ]
    if not exact.empty:
        return exact

    return frame[
        frame["doc_id"].astype(str).str.contains(re.escape(q), case=False, na=False)
        | frame["document_name"].astype(str).str.contains(
            re.escape(q), case=False, na=False
        )
    ]


@mcp.tool()
def get_chain_elements(
    doc_id: str = "",
    kind: str = "prem",
    chain: str = "",
    include_text: bool = False,
    limit: int = 100,
) -> str:
    """Restituisce premesse (prem) o conclusioni (conc) di una catena argomentativa."""

    chain = str(chain or "").strip().upper()
    kind = str(kind or "").strip().casefold()

    if chain and doc_id == "":
        return _json({
            "ok": False,
            "error": "MISSING_DOC_ID",
            "message": "Per cercare elementi di una sentenza devi fornire doc_id.",
        })

    if chain and not re.fullmatch(r"[A-Z]+", chain):
        return _json({
            "ok": False,
            "error": "INVALID_CHAIN",
            "message": "chain deve contenere solo lettere."
        })

    if kind not in {"prem", "conc"}:
        return _json({
            "ok": False,
            "error": "INVALID_KIND",
            "message": "kind deve essere 'prem' oppure 'conc'."
        })

    query_df = _filter_doc(df, doc_id)
    query_df = query_df[
        query_df["element"].astype(str).str.strip().str.casefold() == kind
    ]

    if chain:
        query_df = query_df[
            query_df["chain"].astype(str).str.strip().str.upper() == chain
        ]

    query_df = query_df.head(max(1, min(int(limit), 500)))

    if include_text:
        results = [{"id": row["id"], "text": row["text"]} for _, row in query_df.iterrows()]
    else:
        results = [{"id": row["id"]} for _, row in query_df.iterrows()]

    return _json({
        "ok": True,
        "count": len(results),
        "doc_id": doc_id or None,
        "chain": chain,
        "kind": kind,
        "results": results,
    })


@mcp.tool()
def get_relations(
    target_id: str,
    relation_type: Literal["sup", "att"],
    doc_id: str = "",
) -> str:
    """Restituisce gli elementi che supportano o attaccano target_id."""
    target_id = str(target_id or "").strip()
    if not target_id:
        return _json(
            {"ok": False, "error": "INVALID_TARGET_ID", "message": "target_id vuoto."}
        )

    query_df = _filter_doc(df, doc_id)

    def contains_target(value):
        return target_id in [str(x) for x in as_list(value)]

    results_df = query_df[query_df[relation_type].apply(contains_target)]
    results = [
        {"id": row["id"], "relation_type": relation_type, "target_id": target_id}
        for _, row in results_df.iterrows()
    ]

    return _json(
        {
            "ok": True,
            "count": len(results),
            "target_id": target_id,
            "relation_type": relation_type,
            "doc_id": doc_id or None,
            "results": results,
        }
    )


@mcp.tool()
def get_document_elements(
    doc_id: str = "",
    kind: str = "conc",
    include_text: bool = False,
    limit: int = 100,
) -> str:
    """Recupera tutti gli elementi (prem/conc) di un documento."""

    doc_id = str(doc_id or "").strip()
    kind = str(kind or "").strip().casefold()

    if not doc_id:
        return _json({
            "ok": False,
            "error": "MISSING_DOC_ID",
            "message": "doc_id è obbligatorio."
        })

    if kind not in {"prem", "conc"}:
        return _json({
            "ok": False,
            "error": "INVALID_KIND",
            "message": "kind deve essere 'prem' oppure 'conc'."
        })

    query_df = _filter_doc(df, doc_id)
    query_df = query_df[
        query_df["element"].astype(str).str.strip().str.casefold() == kind
    ]
    query_df = query_df.head(max(1, min(int(limit), 500)))

    results = []
    for _, row in query_df.iterrows():
        item = {
            "id": str(row.get("id", "")),
            "chain": str(row.get("chain", "")),
            "kind": str(row.get("element", "")),
        }
        if include_text:
            item["text"] = str(row.get("text", ""))
        results.append(item)

    return _json({
        "ok": True,
        "doc_id": doc_id,
        "kind": kind,
        "count": len(results),
        "results": results,
    })


@mcp.tool()
def get_metadata(doc_id: str) -> str:
    """Restituisce giudici, parti e anno di una sentenza."""
    doc_id = str(doc_id or "").strip()
    if not doc_id:
        return _json(
            {"ok": False, "error": "INVALID_DOC_ID", "message": "doc_id vuoto."}
        )

    results = find_case_metadata(df, doc_id, max_results=5)
    if not results:
        return _json(
            {
                "ok": False,
                "error": "CASE_NOT_FOUND",
                "message": f"Nessuna sentenza trovata per '{doc_id}'.",
                "query": doc_id,
            }
        )

    compact = [
        {
            "doc_id": item.get("doc_id"),
            "document_name": item.get("document_name"),
            "judges": as_list(item.get("judges")),
            "parties": as_list(item.get("parties")),
            "year": item.get("year"),
        }
        for item in results
    ]

    return _json({"ok": True, "count": len(compact), "results": compact})


@mcp.tool()
def list_cases(query: str = "", limit: int = 20) -> str:
    """Elenca le sentenze disponibili o risolve un nome ambiguo."""
    try:
        limit = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        limit = 20

    docs_df = df[["doc_id", "document_name"]].drop_duplicates().copy()

    q = str(query or "").strip()
    if q:
        doc_id = docs_df["doc_id"].astype(str)
        doc_name = docs_df["document_name"].astype(str)
        mask = (
            doc_id.str.contains(re.escape(q), case=False, na=False)
            | doc_name.str.contains(re.escape(q), case=False, na=False)
        )
        docs_df = docs_df[mask]

    results = docs_df.head(limit).to_dict(orient="records")
    return _json({"ok": True, "count": len(results), "query": q, "results": results})


@mcp.tool()
def find_cases_by_judge(judge: str, limit: int = 50) -> str:
    """Trova le sentenze in cui compare il giudice indicato."""
    return _json(find_cases_by_judge_impl(df, judge, max_results=limit))


@mcp.tool()
def search_cases_by_topic(topic_query: str, limit: int = 10) -> str:
    """Trova le sentenze più pertinenti a un argomento."""
    try:
        results = search_cases_by_topic_impl(topic_query, df, embedding_model, docs, embeddings, top_k=limit)
    except Exception as exc:
        return f"Errore nella ricerca per argomento: {exc}"
    if not results:
        return f"Nessuna sentenza rilevante trovata per '{topic_query}'."
    return _json(results)


@mcp.tool()
def search_semantic_topic(topic_query: str, top_k: int = 3) -> str:
    """Ricerca semantica per domande concettuali (non usare per metadati, giudici, parti, anno o doc_id)."""
    q = str(topic_query or "").strip()
    if not q:
        return _json(
            {"ok": False, "error": "EMPTY_QUERY", "message": "topic_query vuoto."}
        )

    structured_terms = (
        "giudice", "giudici", "judge", "judges",
        "parte", "parti", "party", "parties",
        "anno", "year", "doc_id", "identificativo", "sentenza",
    )
    q_lower = q.casefold()

    if any(term in q_lower for term in structured_terms):
        return _json(
            {
                "ok": False,
                "error": "ROUTING_REQUIRED",
                "message": "Richiesta strutturata: usare get_metadata/list_cases anziché search_semantic_topic.",
            }
        )

    if not semantic_enabled:
        return _json(
            {
                "ok": False,
                "error": "SEMANTIC_SEARCH_UNAVAILABLE",
                "message": "sentence-transformers non è installato.",
            }
        )

    try:
        top_k = max(1, min(int(top_k), 10))
    except (TypeError, ValueError):
        top_k = 3

    results = semantic_search(q, embedding_model, docs, embeddings, top_k=top_k)
    return _json({"ok": True, "count": len(results), "query": q, "results": results})


if __name__ == "__main__":
    mcp.run(transport="stdio")
