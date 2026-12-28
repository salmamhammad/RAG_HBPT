# chat.py – Interactive chat with RAG and personalisation (config‑driven)

import os
import argparse
import yaml
import torch
import pandas as pd
from memory import CSVRAGEngine
from dotenv import load_dotenv

load_dotenv()
api = os.getenv("GROQ_API")

# Import the Inferencer class from infer4 (or define it here)
# We'll import it dynamically to avoid duplication
try:
    from infer4 import Inferencer
except ImportError:
    # If infer4 is not available, define a minimal version
    print("Warning: infer4 not found, using a fallback inference class.")
    # Define a fallback (but this is not recommended)
    raise ImportError("Please ensure infer4.py is in the same directory.")

def main(config_path):
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    infer_cfg = config['inference']
    checkpoint_dir = infer_cfg['checkpoint_dir']
    qwen_path = infer_cfg.get('qwen_path', './models/Qwen3-8B')
    use_4bit = infer_cfg.get('use_4bit', True)
    training_data_path = infer_cfg.get('training_data_path', None)
    if training_data_path is None:
        data_source = infer_cfg.get('data_source', {})
        if data_source.get('type') == 'csv':
            training_data_path = data_source.get('csv_path')

    # Initialize the inference engine
    # We need to pass the training_data_path for propensity fitting
    inferencer = Inferencer(checkpoint_dir, qwen_path, use_4bit, training_data_path)

    # Initialize RAG (could be memory‑heavy; we can optionally skip if OOM)
    try:
        rag = CSVRAGEngine()
        rag_available = True
    except (ImportError, RuntimeError) as e:
        print(f"RAG engine not available: {e}. Running without retrieval.")
        rag_available = False

    # Get patient data from CSV if provided in config
    patient_data = None
    data_source = infer_cfg.get('data_source', {})
    if data_source.get('type') == 'csv':
        csv_path = data_source.get('csv_path')
        row_index = data_source.get('row_index', 0)
        try:
            # Use the inference engine to get predictions for this patient
            # We'll call predict_from_csv_row which returns a dict with 'response', 'cate', etc.
            patient_data = inferencer.predict_from_csv_row(csv_path, row_index)
            print(f"Loaded patient from {csv_path}, row {row_index}:")
            print(f"  Response: {patient_data['response']:.4f}")
            print(f"  CATE: {patient_data['cate']:.4f}")
            print(f"  Confidence: {patient_data['confidence']:.4f}\n")
        except Exception as e:
            print(f"Could not load patient data: {e}")
            patient_data = None

    print("\n=== Clinical AI Assistant (RAG + Personalization) ===\n")
    print("Ask about datasets, treatments, CATE, or clinical patterns.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
        if not user_input:
            continue

        # If RAG is available, retrieve and answer
        if rag_available:
            result = rag.answer(user_input, patient_data=patient_data)
            answer = result['answer']
            sources = result.get('sources', [])
        else:
            # Fallback: generate a simple response without retrieval
            # We could use the local Qwen directly, but we'll keep it simple.
            answer = "I don't have retrieval capabilities right now. Please try again later."
            sources = []

        print(f"Assistant: {answer}\n")
        if sources:
            print(f"  (Retrieved {len(sources)} relevant insights)\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file (same as used for inference)")
    args = parser.parse_args()
    main(args.config)