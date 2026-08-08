import os
from collections import Counter
from agent import *


def run_exploratory_analysis(df):
    if df.empty:
        print("Il DataFrame è vuoto. Impossibile procedere con l'analisi.")
        return

    print("="*60)
    print("   DEMOSTHENES CORPUS - EXPLORATORY DATA ANALYSIS (FOLDER EDA)")
    print("="*60)
    
    print(f"\nPanoramica Generale:")
    print(f"  - Totale elementi annotati estratti: {len(df)}")
    print(f"  - Totale file JSON elaborati: {df['file'].nunique()}")
    print(f"  - Documenti/Sentenze univoci: {df['doc_id'].nunique()}")

    print(f"\nArgument Detection / Classification (Elementi):")
    if 'element' in df.columns:
        print(df['element'].value_counts().to_string())
    
    print(f"\nType Classification (solo per Prem):")
    prems_df = df[df['element'] == 'prem']
    types_flat = [t for sublist in prems_df['type'] for t in (sublist if isinstance(sublist, list) else [sublist])]
    for k, v in Counter(types_flat).items():
        print(f"  - Tipo '{k}': {v}")

    print(f"\nArgument Schemes (solo per Prem):")
    schemes_flat = [s for sublist in prems_df['schemes'] for s in (sublist if isinstance(sublist, list) else [sublist])]
    if schemes_flat:
        for k, v in Counter(schemes_flat).items():
            print(f"  - Schema '{k}': {v}")
    else:
        print("  - Nessun attributo 'S' (Schema) trovato nelle premesse.")

    if 'text' in df.columns and df['text'].str.len().sum() > 0:
        df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
        print(f"\n[5] Statistiche Lunghezza Testo (Parole):")
        print(f"  - Media parole per elemento: {df['word_count'].mean():.2f}")

    print(f"\nArgument Structure & Relations (Link Prediction):")
    total_sup = df['sup'].apply(lambda x: len(x) if isinstance(x, list) else 0).sum()
    total_att = df['att'].apply(lambda x: len(x) if isinstance(x, list) else 0).sum()
    
    print(f"  - Totale relazioni di Supporto (SUP): {total_sup}")
    print(f"  - Totale relazioni di Attacco/Contestazione (ATT): {total_att}")
    print(f"  - Elementi con almeno un supporto: {(df['sup'].apply(len) > 0).sum()}")
    print(f"  - Elementi con almeno un attacco: {(df['att'].apply(len) > 0).sum()}")
    
    print("="*60)

if __name__ == "__main__":
    JSON_FOLDER = os.path.join(os.path.dirname(__file__), "demosthenes_updated_json")

    df = load_dataset_from_folder(JSON_FOLDER)
    run_exploratory_analysis(df)
    