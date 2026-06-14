import csv
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
import os
from dotenv import load_dotenv

# Load API keys
load_dotenv()

def load_and_chunk_csvs():
    """
    Reads the 3 relational CSV files and converts each row into a readable English sentence.
    This is called 'Semantic Chunking' for structured data!
    """
    chunks = []
    metadatas = []
    
    print("Loading Customers...")
    with open("csv_data/customers.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # We construct a highly descriptive sentence for the AI to understand!
            sentence = f"Customer Information: User ID {row['customer_id']} is named {row['name']}. They live in {row['city']} and have a {row['loyalty_tier']} loyalty tier. Their account is {row['account_age_days']} days old."
            chunks.append(sentence)
            metadatas.append({"source": "customers.csv", "type": "customer", "id": row['customer_id']})
            
    print("Loading Products...")
    with open("csv_data/products.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sentence = f"Product Information: Product ID {row['product_id']} is a {row['product_name']} in the {row['category']} category. Description: {row['description']}. It costs ${row['price']} and we have {row['stock_quantity']} in stock."
            chunks.append(sentence)
            metadatas.append({"source": "products.csv", "type": "product", "id": row['product_id']})
            
    print("Loading Orders...")
    with open("csv_data/orders.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sentence = f"Order Transaction: On {row['order_date']}, Customer ID {row['customer_id']} purchased Product ID {row['product_id']} under Order ID {row['order_id']}. They left a review score of {row['review_score']}/5 saying: '{row['review_text']}'."
            chunks.append(sentence)
            metadatas.append({"source": "orders.csv", "type": "order", "id": row['order_id']})
            
    return chunks, metadatas

def main():
    print("=== STARTING CSV RAG PIPELINE ===")
    
    # 1. Load , Transform and embedding the data
    chunks, metadatas = load_and_chunk_csvs()

    embeddings  = SentenceTransformer("all-MiniLM-L6-v2").encode(chunks).tolist()
    chunk_ids = [f"id_{i}" for i in range(len(chunks))]

    print(f"Successfully transformed {len(chunks)} total CSV rows into Semantic English Chunks!")
    
    # 2. Setup Database (Your turn!)
    DB_PATH = "csv_chroma_db"
    print(f"\nInitializing ChromaDB at {DB_PATH}...")
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    collection = chroma_client.get_or_create_collection(name="practice_knowledge_csv",metadata={"hnsw:space": "cosine"})
    
    # 3.Upsert (Your turn!)
    print("Saving to ChromaDB...")
    collection.upsert(
        ids=chunk_ids,#self genrate
        embeddings=embeddings,#embedding model throught santance transformer
        documents=chunks,#RecursiveCharacterTextSplitter
        metadatas=metadatas#self genrate
    )
    print("Ingestion Complete! The Database is ready.")
    
    USER_QUESTION = input("\nAsk your AI Data Engineering question: ")
    print(f"\nSearching for: {USER_QUESTION}")
    
    query_embedding = SentenceTransformer("all-MiniLM-L6-v2").encode(USER_QUESTION).tolist()


    result = collection.query(query_embeddings = [query_embedding],
    n_results=3, # Let's pull the top 3 chunks to be safe!
    # include=["documents", "metadatas", "distances", "embeddings"]
    )

    # print(json.dumps(result, indent=4))

    print("\nExtracting context and asking Gemini...")

    retrieved_text = "\n\n".join(result['documents'][0])

    client = genai.Client()
    
    # Build the strict prompt for the AI
    prompt = f"""
    You are an AI Data ANALYST Expert. Answer the user's question using ONLY the retrieved context below. 
    If the answer is not in the context, say "I do not have enough information."
    
    Retrieved Context:
    {retrieved_text}

    Query:{USER_QUESTION}
    """
    
    # Send it to the Flash model!
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    
    print("\n==================================")
    print("🤖 GEMINI'S FINAL ANSWER:")
    print("==================================\n")
    print(response.text)
    
if __name__ == "__main__":
    main()
