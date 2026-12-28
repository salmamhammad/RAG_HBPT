import pandas as pd, uuid, json

def index_medical_qa(chroma_manager, qa_path, collection="medical_qa", max_rows=5000):
    docs, metas, ids = [], [], []
    with open(qa_path) as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            row = json.loads(line)
            question = row.get("question", "")
            answer = row.get("answer", "")
            docs.append(f"Q: {question}\nA: {answer}")
            metas.append({"source": row.get("source", "unknown"), "type": "qa"})
            ids.append(str(uuid.uuid4()))
    chroma_manager.add_documents(collection, docs, metas, ids)
    print(f"Indexed {len(docs)} QA pairs")