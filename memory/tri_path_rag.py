# phase6_memory/tri_path_rag.py
import pickle
import os
from .chroma_manager import ChromaManager

class TriPathRAG:
    def __init__(self, chroma_dir="./data/chroma_db",
                 graph_path="data/knowledge_graph.pkl"):
        self.chroma = ChromaManager(persist_directory=chroma_dir)
        if os.path.exists(graph_path):
            with open(graph_path, "rb") as f:
                self.graph = pickle.load(f)
        else:
            self.graph = None

    def _dynamic_constraints(self, patient_data: dict):
        """Evaluate real clinical rules against the actual patient."""
        age = patient_data.get("age", 0)
        creat = patient_data.get("creatinine", 0.0)
        wbc = patient_data.get("wbc", 0.0)
        bilirubin = patient_data.get("bilirubin", 0.0)

        constraints = []

        # RULE 1
        if age > 80 and creat > 2.0:
            constraints.append(
                "CONTRAINDICATION: Vasopressors forbidden (Age>80 AND Creatinine>2.0)."
            )

        # RULE 2
        if bilirubin > 5.0:
            constraints.append(
                "WARNING: Vasopressors risky (Bilirubin>5.0, severe liver failure)."
            )

        # RULE 3
        if wbc < 4.0:
            constraints.append(
                "WARNING: Patient is immunosuppressed (WBC<4.0)."
            )

        return constraints

    def retrieve(self, query, patient_data: dict):
        lit, notes = [], []

        try:
            lit_docs = self.chroma.query("guidelines", query, n_results=2)
            lit = [d.get("document", "") for d in lit_docs]
        except Exception as e:
            print(f"[RAG Guidelines] {e}")

        try:
            notes_docs = self.chroma.query("notes", query, n_results=2)
            notes = [d.get("document", "") for d in notes_docs]
        except Exception as e:
            print(f"[RAG Notes] {e}")

        constraints = self._dynamic_constraints(patient_data)

        return {
            "literature": lit,
            "notes": notes,
            "constraints": constraints,
        }