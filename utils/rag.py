import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import numpy as np
import threading
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model once
model = SentenceTransformer("all-MiniLM-L6-v2")

KB = []
kb_texts = []
kb_embeddings = None
kb_lock = threading.Lock()


def load_kb():
    global KB, kb_texts, kb_embeddings
    with kb_lock:
        try:
            with open("utils/knowledge_base.json") as f:
                KB = json.load(f)
            
            kb_texts = [
                f"{item['attack']} {item['description']} {item['indicators']}"
                for item in KB
            ]
            
            if kb_texts:
                kb_embeddings = model.encode(kb_texts)
            else:
                kb_embeddings = np.array([])
            print(f"✅ Threat Intelligence KB loaded: {len(kb_texts)} signatures index.")
        except Exception as e:
            print(f"❌ Failed to load Threat Intel KB: {str(e)}")


# Expose public reload function
def reload_knowledge_base():
    load_kb()


# Initial load on import
load_kb()


def retrieve_context(query, top_k=2):
    query_embedding = model.encode([query])

    with kb_lock:
        current_embeddings = kb_embeddings
        current_texts = kb_texts

    if current_embeddings is None or len(current_embeddings) == 0:
        return "No threat intelligence signatures loaded."

    similarities = cosine_similarity(query_embedding, current_embeddings)[0]

    actual_k = min(top_k, len(current_texts))
    if actual_k <= 0:
        return "No signatures found."

    top_indices = np.argsort(similarities)[-actual_k:][::-1]

    context = "\n\n".join([current_texts[i] for i in top_indices])

    return context