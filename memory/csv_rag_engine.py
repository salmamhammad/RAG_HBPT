import os
from memory.chroma_manager import ChromaManager
from LLM.groq_loader import GroqLoader
class CSVRAGEngine:
    def __init__(self, chroma_manager=None, qwen_model_path="./models/Qwen3-8B", use_4bit=True, device: str = None):
        self.chroma = chroma_manager if chroma_manager else ChromaManager(persist_directory="./data/chroma_db")
        self.api=os.getenv("GROQ_API")
        self.qwen = GroqLoader()
        
            


    def retrieve(self, query: str, n_results: int = 5):
        """Retrieve relevant knowledge from the CSV knowledge collection."""
        results = self.chroma.query("csv_knowledge", query, n_results)
        return results

    def answer(self, query: str, patient_data: dict = None) -> dict:
        # Retrieve context
        docs = self.retrieve(query, n_results=5)
        context = "\n".join([doc['document'] for doc in docs])

        # Build patient summary if provided
        patient_summary = ""
        if patient_data:
            response = patient_data.get('response', 'N/A')
            cate = patient_data.get('cate', 'N/A')
            confidence = patient_data.get('confidence', 'N/A')
            patient_summary = (f"Patient predicted response: {response:.2f}, "
                           f"CATE: {cate:.2f}, Confidence: {confidence:.2f}.")

        # Build prompt
        system_prompt = (
            "You are a clinical AI assistant. Use the provided context from previous datasets "
            "and the patient's personalized predictions to answer the user's question. "
            "Be concise, evidence-based, and actionable."
        )
        user_content = f"Context from prior datasets:\n{context}\n\n{patient_summary}\n\nQuestion: {query}"
        full_prompt = f"{system_prompt}\n\n{user_content}"

        # Generate answer
        answer = self.qwen.generate(full_prompt, max_new_tokens=300, temperature=0.7)

        return {
            "answer": answer,
            "sources": docs,
            "context": context
        }