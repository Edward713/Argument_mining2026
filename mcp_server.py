import json
import re
import sys
from pathlib import Path
from typing import Literal, Optional

from mcp.server.fastmcp import FastMCP

from pre_agent import (
    find_case_metadata,
    prepare_agent_data,
    semantic_search,
    find_cases_by_judge as find_cases_by_judge_impl,
    search_cases_by_topic as search_cases_by_topic_impl,
)
from data_utils import as_list


mcp = FastMCP("MCP Server")

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "demosthenes_updated_json"

print(
    f"[MCP] Inizializzazione dataset: {DATASET_DIR}",
    file=sys.stderr,
)

try:
    df, embedding_model, docs, embeddings, semantic_enabled = prepare_agent_data(
        DATASET_DIR
    )
except Exception as exc:
    print(f"[MCP] Errore caricamento dataset: {exc}", file=sys.stderr)
    raise

if df.empty:
    raise RuntimeError(
        f"Dataset vuoto: nessun JSON trovato in '{DATASET_DIR}'."
    )

print(
    f"[MCP] Dati caricati: {len(df)} annotazioni, "
    f"{df['doc_id'].nunique()} documenti, "
    f"semantic_search={'ON' if semantic_enabled else 'OFF'}",
    file=sys.stderr,
)


def _json(data):
    return json.dumps(data, ensure_ascii=False, default=str)


def _filter_doc(frame, doc_id):
    if not doc_id:
        return frame

    q = str(doc_id).strip().casefold()
    if not q:
        return frame

    #match esatto su ID o nome.
    exact = frame[
        frame["doc_id"].astype(str).str.casefold().eq(q)
        | frame["document_name"].astype(str).str.casefold().eq(q)
    ]
    if not exact.empty:
        return exact

    #Fallback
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
    """
    Restituisce le premesse o le conclusioni di una catena argomentativa.

    kind:
        - "prem" = premesse
        - "conc" = conclusioni

    include_text=False restituisce solo gli identificativi,
    riducendo il consumo di token.
    """

    chain = str(chain or "").strip().upper()
    kind = str(kind or "").strip().casefold()

    if chain and doc_id == "":
        return _json({
            "ok": False,
            "error": "MISSING_DOC_ID",
            "message": (
                "Il parametro 'chain' identifica una catena, non una sentenza. "
                "Per cercare elementi di una sentenza devi fornire doc_id."
            )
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
        results = [
            {
                "id": row["id"],
                "text": row["text"],
            }
            for _, row in query_df.iterrows()
        ]
    else:
        results = [
            {
                "id": row["id"],
            }
            for _, row in query_df.iterrows()
        ]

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
    """
    Restituisce gli elementi che supportano o attaccano target_id.
    """
    target_id = str(target_id or "").strip()
    if not target_id:
        return _json(
            {"ok": False, "error": "INVALID_TARGET_ID", "message": "target_id vuoto."}
        )

    query_df = _filter_doc(df, doc_id)

    def contains_target(value):
        return target_id in [str(x) for x in as_list(value)]

    results_df = query_df[query_df[relation_type].apply(contains_target)]


    include_text = False
    if include_text:
        results = [
            {
                "id": row["id"],
                "text": row["text"],
                "relation_type": relation_type,
                "target_id": target_id,
            }
            for _, row in results_df.iterrows()
        ]
    else:
        results = [
            {
                "id": row["id"],
                "relation_type": relation_type,
                "target_id": target_id,
            }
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
    """Recupera tutti gli elementi di un determinato tipo per un documento."""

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
    """
    Restituisce gli altri dati di una sentenza.

    Cerca prima un match esatto su doc_id/document_name e poi un match
    parziale. Se judges/parties/year non sono presenti nel JSON, agent.py
    prova a inferirli dal testo del documento.
    """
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

    compact = []
    for item in results:
        compact.append(
            {
                "doc_id": item.get("doc_id"),
                "document_name": item.get("document_name"),
                "judges": as_list(item.get("judges")),
                "parties": as_list(item.get("parties")),
                "year": item.get("year"),
            }
        )

    return _json(
        {
            "ok": True,
            "count": len(compact),
            "results": compact,
        }
    )


@mcp.tool()
def list_cases(query: str = "", limit: int = 20) -> str:
    """
    Elenca le sentenze disponibili o risolve un nome ambiguo.
    """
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

    return _json(
        {
            "ok": True,
            "count": len(results),
            "query": q,
            "results": results,
        }
    )


@mcp.tool()
def find_cases_by_judge(judge: str, limit: int = 50) -> str:
    """Trova le sentenze in cui compare il giudice indicato."""
    if df is None or df.empty:
        return "Nessun dato disponibile."
    return _json(find_cases_by_judge_impl(df, judge, max_results=limit))


@mcp.tool()
def search_cases_by_topic(topic_query: str, limit: int = 10) -> str:
    """Trova le sentenze più pertinenti a un argomento"""
    if df is None or df.empty:
        return "Nessun dato disponibile."
    try:
        results = search_cases_by_topic_impl(topic_query, df, embedding_model, docs, embeddings, top_k=limit)
    except Exception as exc:
        return f"Errore nella ricerca per argomento: {exc}"
    if not results:
        return f"Nessuna sentenza rilevante trovata per '{topic_query}'."
    return _json(results)

@mcp.tool()
def search_semantic_topic(topic_query: str, top_k: int = 3) -> str:
    """
    Ricerca per domande/tematiche. Ultima spiaggia

    Non usare per giudici, parti, anno, doc_id o identificativi.
    """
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
                "message": (
                    "Richiesta strutturata: usare get_metadata/list_cases "
                    "anziché search_semantic_topic."
                ),
            }
        )

    if not semantic_enabled:
        return _json(
            {
                "ok": False,
                "error": "SEMANTIC_SEARCH_UNAVAILABLE",
                "message": (
                    "sentence-transformers non è installato. "
                    "Installa sentence-transformers per abilitare la ricerca semantica."
                ),
            }
        )

    try:
        top_k = max(1, min(int(top_k), 10))
    except (TypeError, ValueError):
        top_k = 3

    results = semantic_search(q, embedding_model, docs, embeddings, top_k=top_k)

    return _json(
        {
            "ok": True,
            "count": len(results),
            "query": q,
            "results": results,
        }
    )

if __name__ == "__main__":
    mcp.run(transport="stdio")
