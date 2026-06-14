import os
import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------
# SENIOR DE NOTE:
# Traditional pipeline: Run Airflow -> Run SQL checks -> Alert if row count drops
# AI DE pipeline: Run Airflow -> Append new embeddings -> Alert if user queries drift
# ---------------------------------------------------------

DB_PATH = "local_chroma_db"

def simulate_daily_data_sync(collection, embedding_model):
    """
    Plain English: The daily job that checks if writers added new policies and indexes them.
    Technical term: Incremental Vector Ingestion pipeline.
    """
    print("=== [TASK 1: DAILY SYNC] Checking for new corporate documents ===")
    
    # Let's simulate a new policy that was written today
    new_docs = {
        "workplace_safety_chunk_0": {
            "text": "4. Workplace Safety: Fire exits must remain clear at all times. Emergency drills are held semi-annually in June and December.",
            "source": "workplace_safety.txt"
        }
    }
    
    # Check if they are already in the DB
    existing_ids = collection.get()['ids']
    
    new_ids = []
    new_embeddings = []
    new_texts = []
    new_metadata = []
    
    for doc_id, doc_data in new_docs.items():
        if doc_id not in existing_ids:
            print(f"New document update found: '{doc_data['text'][:50]}...'")
            new_ids.append(doc_id)
            new_texts.append(doc_data['text'])
            new_metadata.append({"source": doc_data['source']})
            # Generate embedding
            embedding = embedding_model.encode(doc_data['text']).tolist()
            new_embeddings.append(embedding)
            
    if new_ids:
        collection.add(
            ids=new_ids,
            embeddings=new_embeddings,
            documents=new_texts,
            metadatas=new_metadata
        )
        print(f"Daily Sync Complete: Appended {len(new_ids)} new vector record(s) to ChromaDB.")
    else:
        print("Daily Sync Complete: No new document changes found.")


def detect_query_drift(collection, embedding_model, user_queries):
    """
    Plain English: If users start asking questions about something that isn't in our corporate database (like 'How do I buy stocks?'), we need to alert the team that our database has a 'knowledge gap'.
    Technical term: Semantic Drift / Out-of-Distribution Query Detection.
    """
    print("\n=== [TASK 2: DRIFT MONITORING] Analyzing User Queries for Knowledge Gaps ===")
    
    # If the vector distance between the user's question and our closest document is greater than 1.25,
    # it means the query is completely unrelated to anything we have indexed.
    DRIFT_DISTANCE_THRESHOLD = 1.25
    
    for query in user_queries:
        query_vector = embedding_model.encode([query]).tolist()
        
        # Query ChromaDB for the single closest match
        results = collection.query(
            query_embeddings=query_vector,
            n_results=1
        )
        
        best_distance = results['distances'][0][0]
        best_doc = results['documents'][0][0]
        
        print(f"\nUser Query: '{query}'")
        print(f" -> Closest document: '{best_doc[:60]}...'")
        print(f" -> Mathematical distance: {best_distance:.4f}")
        
        if best_distance > DRIFT_DISTANCE_THRESHOLD:
            print(f" [ALERT] Data Drift Detected! Query is out of context.")
            print(f"   Reason: User is asking about something we have no documentation for. We must update the library.")
        else:
            print(f" [OK] Query is within corporate knowledge domain.")


def run_llm_evaluation_simulation():
    """
    Plain English: Setting up a checker to verify if the AI's final answer was actually based on the facts we retrieved, or if the AI just hallucinated (invented) the answer.
    Technical term: RAG Triad Evaluation (Faithfulness & Relevance).
    """
    print("\n=== [TASK 3: QUALITY EVALUATION] Simulating Answer Verification ===")
    
    # Let's mock a generation log
    eval_case = {
        "query": "What is the remote work budget?",
        "retrieved_context": "New hires receive a one-time home office setup stipend of $1,000.",
        "ai_answer": "You get a remote work budget of $5,000 to buy a gaming laptop." # Clearly a hallucination!
    }
    
    print(f"Query: {eval_case['query']}")
    print(f"Retrieved Fact: {eval_case['retrieved_context']}")
    print(f"AI Response: {eval_case['ai_answer']}")
    
    # Plain English Check: Does the response contain values/claims not present in the context?
    # Context says $1,000. AI claims $5,000.
    is_faithful = "$1,000" in eval_case['ai_answer'] or "1000" in eval_case['ai_answer']
    
    if not is_faithful:
        print(" [EVAL ALERT] Hallucination Detected!")
        print("   Reason: The AI's answer claims a budget ($5,000) that is not supported by the retrieved context ($1,000).")
    else:
        print(" [EVAL OK] Answer is faithful to retrieved context.")


def main():
    # Load model and database
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    collection = chroma_client.get_or_create_collection(name="omnicorp_knowledge")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # 1. Run incremental update sync
    simulate_daily_data_sync(collection, embedding_model)
    
    # 2. Run drift detection on sample queries
    sample_user_queries = [
        "How much is the home office refresh budget?", # Should match remote work budget
        "How do I cook a pepperoni pizza in a microwave?", # Out of domain / Drift!
        "When is the next office fire drill?" # Safety policy (ingested during task 1)
    ]
    detect_query_drift(collection, embedding_model, sample_user_queries)
    
    # 3. Run LLM evaluation simulation
    run_llm_evaluation_simulation()

if __name__ == "__main__":
    main()
