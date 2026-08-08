from mcp.server.fastmcp import FastMCP
from typing import Literal

# Importiamo le funzioni dal tuo agent.py e data_utils.py
from agent import prepare_agent_data, semantic_search
from data_utils import as_list

# Inizializziamo il server MCP
mcp = FastMCP("Demosthenes Legal MCP Server")

# Caricamento globale dei dati all'avvio del server
print("Inizializzazione dei dati per il server MCP")
try:
    df, embedding_model, docs, embeddings = prepare_agent_data()
except Exception as e:
    print(f"Errore durante la preparazione dei dati: {e}")
    df, embedding_model, docs, embeddings = None, None, None, None
print(f"Dati caricati. Annotazioni: {len(df)}")

@mcp.tool()
def get_chain_premises(chain: str) -> str:
    """
    Estrae le premesse di una specifica catena argomentativa.
    Usa questa funzione quando l'utente chiede delle premesse di una specifica catena (es. 'C', 'A').
    """
    results = df[(df['chain'] == chain) & (df['element'] == 'prem')]
    if results.empty:
        return f"Nessuna premessa trovata per la catena {chain}."
    return "\n".join(results['text'].tolist())

@mcp.tool()
def get_relations(target_id: str, relation_type: Literal["sup", "att"]) -> str:
    """
    Trova le premesse che supportano o attaccano un nodo specifico.
    target_id: L'ID del nodo (es. 'C3', 'A1').
    relation_type: Usa 'sup' per supporto, 'att' per attacco.
    """
    results = df[df[relation_type].apply(lambda x: target_id in as_list(x))]
    if results.empty:
        return f"Nessuna relazione di tipo '{relation_type}' trovata per il nodo {target_id}."
    return "\n".join(results['text'].tolist())

@mcp.tool()
def get_metadata() -> str:
    """
    Estrae i metadati principali (giudici, parti, anno) dai documenti del corpus.
    Usa questa funzione per rispondere a domande su chi sono i giudici, le parti coinvolte o l'anno della sentenza.
    """
    metadata_summary = df[['doc_id', 'judges', 'parties', 'year']].drop_duplicates().to_string()
    return metadata_summary

@mcp.tool()
def search_semantic_topic(topic_query: str) -> str:
    """
    Cerca sentenze per argomento o tema semantico (es. 'aiuti di Stato', 'tasse').
    Esegue una ricerca vettoriale (embedding) sulla knowledge base.
    """
    results = semantic_search(topic_query, embedding_model, docs, embeddings)
    if not results:
        return "Nessun documento rilevante trovato per questo argomento."
    return "\n".join(results)

if __name__ == "__main__":
    # Esegue il server sfruttando lo standard input/output (STDIO),
    # che è il metodo di comunicazione standard per il protocollo MCP.
    mcp.run(transport='stdio')