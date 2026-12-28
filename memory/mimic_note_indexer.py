import pandas as pd
from .chroma_manager import ChromaManager

def index_mimic_notes(chroma: ChromaManager, csv_path="data/documents/mimic_note_sample.csv"):
    df = pd.read_csv(csv_path)
    docs, metas, ids = [], [], []
    
    for i, row in df.head(1000).iterrows():
        text = str(row.get("text", ""))
        if len(text) > 100:
            docs.append(text[:1500])
            metas.append({"note_type": row.get("note_type", "unknown")})
            ids.append(f"note_{i}")
            
    chroma.add_documents("notes", docs, metas, ids)