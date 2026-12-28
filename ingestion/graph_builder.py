# ingestion/graph_builder.py
import pandas as pd
import networkx as nx
import pickle
import os

def build_knowledge_graph(csv_path="data/documents/datasets/mimic_cohort.csv"):
    print("Building Knowledge Graph...")
    
    # 1. Initialize an empty Directed Graph
    G = nx.DiGraph()
    
    # Check if the CSV exists (If not, we will use a MOCK graph for testing)
    if not os.path.exists(csv_path):
        print(f"WARNING: {csv_path} not found. Creating a MOCK Knowledge Graph for testing...")
        # Create a mock patient to test the system
        G.add_node("patient_0", type="Patient", age=85, creatinine=2.5)
        G.add_node("vasopressor", type="Treatment")
        G.add_node("severe_renal_impairment", type="Condition")
        
        # Add rules
        G.add_edge("patient_0", "vasopressor", relation="received")
        G.add_edge("patient_0", "severe_renal_impairment", relation="has_condition")
        G.add_edge("severe_renal_impairment", "vasopressor", relation="contraindicated")
        
    else:
        # Read the real MIMIC data
        df = pd.read_csv(csv_path)
        
        # 2. Loop through patients and add rules
        for idx, row in df.head(1000).iterrows():
            pid = f"patient_{idx}"
            
            # Add Patient Node
            G.add_node(pid, type="Patient")
            
            # If the patient received vasopressors (z=1)
            if row["z"] == 1:
                G.add_edge(pid, "vasopressor", relation="received")
                
                # MEDICAL RULE: If Age > 80 and Creatinine > 2.0, Vasopressors are contraindicated
                if row.get("age", 0) > 80 and row.get("creatinine", 0) > 2.0:
                    G.add_edge(pid, "severe_renal_impairment", relation="has_condition")
                    G.add_edge("severe_renal_impairment", "vasopressor", relation="contraindicated")

    # 3. Ensure the directory exists
    os.makedirs("data", exist_ok=True)
    
    # 4. Save the graph to disk
    output_path = "data/knowledge_graph.pkl"
    with open(output_path, "wb") as f:
        pickle.dump(G, f)
        
    print(f"✅ Graph built successfully!")
    print(f"Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()}")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    build_knowledge_graph()