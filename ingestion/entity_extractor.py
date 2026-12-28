import networkx as nx

class MedicalGraphExtractor:
    def __init__(self):
        # In production, use spaCy or an LLM for NER. For now, we use a lightweight graph.
        self.graph = nx.DiGraph()

    def extract_and_build(self, patient_data: dict):
        """Extracts entities and builds a graph."""
        # Example logic based on AIDS dataset
        drug = patient_data.get("treatment", "Unknown")
        age = patient_data.get("Age", 0)
        cd4 = patient_data.get("CD4", 0)
        
        # Add nodes
        self.graph.add_node(drug, type="Drug")
        self.graph.add_node("Patient_X", type="Patient")
        
        # Add edges (Knowledge)
        self.graph.add_edge("Patient_X", drug, relation="Prescribed")
        
        # Hardcoded medical rule (Knowledge Graph constraint)
        if age > 60:
            self.graph.add_edge(drug, "Age>60", relation="Contraindicated")
            
        return self.graph