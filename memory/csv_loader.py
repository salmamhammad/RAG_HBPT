import os
import pandas as pd
from typing import List, Dict, Any
from analytics import generate_analysis_json
import time
class CSVLoader:
    def __init__(self, chroma_manager):
        self.chroma = chroma_manager

    def load_and_index(self, csv_path: str, dataset_name: str = None,
                       treatment_col: str = 'z', outcome_col: str = 'Y') -> None:
        """Read CSV, run analytics, and index as documents in ChromaDB."""
        t_start = time.time()

        print(f"\n{'='*70}")
        print(f"[CSVLoader] {csv_path}")
        print(f"{'='*70}")

        print(f"[CSVLoader] reading CSV ... ", end="", flush=True)
        df = pd.read_csv(csv_path)
        print(f"done ({len(df):,} rows)")

        print(f"[CSVLoader] running Phase 5 analytics "
              f"(this is the slow part — every sub-step is printed below)")
        analytics = generate_analysis_json(
            df,
            target_col=outcome_col,
            group_col=treatment_col,
            n_clusters=3,
            max_rows_for_analytics=5000,   
        )
        print(f"  → running Phase 5 analytics on {len(df)} rows (this can take 1-3 min)...")
        print(f"[CSVLoader] analytics done in {time.time() - t_start:.1f}s")

        print(f"[CSVLoader] building text snippets ...")
        documents, metadatas = [], []

        # 1. Dataset overview
        overview = f"Dataset: {dataset_name}. Rows: {len(df)}. Columns: {list(df.columns)}"
        documents.append(overview)
        metadatas.append({"dataset": dataset_name, "type": "overview"})

        # 2. Descriptive stats
        if 'descriptive_stats' in analytics and 'numeric' in analytics['descriptive_stats']:
            for stat in analytics['descriptive_stats']['numeric']:
                text = (f"Column {stat['column']}: mean={stat['mean']:.2f}, std={stat['std']:.2f}, "
                        f"min={stat['min']:.2f}, max={stat['max']:.2f}, missing={stat['missing']}")
                documents.append(text)
                metadatas.append({"dataset": dataset_name, "column": stat['column'], "type": "stats"})

        # 3. Correlations
        if 'correlations' in analytics and 'top_pairs' in analytics['correlations']:
            for pair in analytics['correlations']['top_pairs']:
                text = f"Correlation: {pair['col1']} vs {pair['col2']} = {pair['corr']:.3f}"
                documents.append(text)
                metadatas.append({"dataset": dataset_name, "type": "correlation"})

        # 4. Regression coefficients
        if 'regression' in analytics and 'coefficients' in analytics['regression']:
            for var, coef in analytics['regression']['coefficients'].items():
                text = f"Regression: {var} coefficient {coef:.3f} (target: {analytics['regression'].get('target', 'outcome')})"
                documents.append(text)
                metadatas.append({"dataset": dataset_name, "type": "regression"})

        # 5. Clusters
        if 'clustering' in analytics and 'cluster_means' in analytics['clustering']:
            for cluster_id, means in analytics['clustering']['cluster_means'].items():
                mean_str = ", ".join([f"{k}: {v:.2f}" for k, v in means.items() if k != 'cluster'])
                text = f"Cluster {cluster_id}: {mean_str}"
                documents.append(text)
                metadatas.append({"dataset": dataset_name, "type": "cluster"})

       

        # Add all documents to ChromaDB collection "csv_knowledge"
        print(f"[CSVLoader] built {len(documents)} snippets")
        if documents:
            print(f"[CSVLoader] embedding + inserting into ChromaDB ...")
            self.chroma.add_documents("csv_knowledge", documents, metadatas)
            print(f"Indexed {len(documents)} documents from {dataset_name}.")
        else:
            print(f"No documents generated for {dataset_name}.")
        print(f"[CSVLoader] fully done in {time.time() - t_start:.1f}s")