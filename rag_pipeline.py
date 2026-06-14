import os
from dotenv import load_dotenv
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from google import genai

# Load environment variables from .env file
load_dotenv()


# ---------------------------------------------------------
# SENIOR DE NOTE:
# Traditional pipeline: Read CSV -> Spark DataFrame -> SQL Table
# AI DE pipeline: Read Documents -> Chunk -> Embed -> Vector DB
# ---------------------------------------------------------

KNOWLEDGE_BASE_DIR = "knowledge_base"
DB_PATH = "local_chroma_db"

def main():
    print("=== [1. INGESTION] Reading source text files ===")
    raw_documents = {}
    
    # Read files from knowledge_base
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        print(f"Error: Directory '{KNOWLEDGE_BASE_DIR}' does not exist.")
        return
        
    for filename in os.listdir(KNOWLEDGE_BASE_DIR):
        if filename.endswith(".txt"):
            filepath = os.path.join(KNOWLEDGE_BASE_DIR, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                raw_documents[filename] = f.read()
            print(f"Loaded: {filename} ({len(raw_documents[filename])} characters)")

    print("\n=== [2. CHUNKING] Splitting documents into digestible paragraphs ===")
    # Plain English: LLMs can't read a whole book at once (or it costs too much). We cut it into smaller pieces.
    chunks = []
    metadata = []
    chunk_ids = []
    chunk_counter = 0

    for filename, text in raw_documents.items():
        # Split by empty lines to get paragraphs
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for idx, paragraph in enumerate(paragraphs):
            chunks.append(paragraph)
            metadata.append({"source": filename, "chunk_idx": idx})
            chunk_ids.append(f"{filename}_chunk_{idx}")
            chunk_counter += 1
            print(f"Created Chunk {chunk_counter} (Source: {filename}):")
            print(f"   --> \"{paragraph[:60]}...\"")

    print(f"\nTotal chunks created: {chunk_counter}")

    print("\n=== [3. EMBEDDING] Initializing model & generating math vectors ===")
    # Plain English: AI does not understand words. It understands distances in space. 
    # An embedding model converts a piece of text into a list of numbers (e.g. 384 numbers).
    # Similar sentences will end up close to each other in this mathematical space.
    print("Loading embedding model 'all-MiniLM-L6-v2' (CPU-friendly, local)...")
    # This downloads the model on the first run (~90MB) and caches it locally.
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    print("Converting chunks to embeddings...")
    embeddings = embedding_model.encode(chunks).tolist()
    print(f"Generated {len(embeddings)} embeddings. Dimension size: {len(embeddings[0])}")
    print(f"Sample vector (first 5 dimensions of Chunk 1): {embeddings[0][:5]}...")

    print("\n=== [4. VECTOR DATABASE] Loading data into ChromaDB ===")
    # Plain English: A database designed to index and search high-dimensional vectors.
    # In traditional DE you index on Primary Keys. Here, you index on Vector Distances.
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    
    # Get or create a collection (equivalent to a table in SQL)
    collection = chroma_client.get_or_create_collection(name="omnicorp_knowledge")
    
    # Insert chunks, metadata, and embeddings into the collection
    collection.add(
        ids=chunk_ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadata
    )
    print(f"Successfully stored {collection.count()} items in ChromaDB collection 'omnicorp_knowledge'.")

    print("\n=== [5. RETRIEVAL] Simulating user search (Query) ===")
    # The user asks a question
    user_query = "What is the remote work budget and setup stipend?"
    print(f"User Question: '{user_query}'")
    
    # We must convert the user's question into the SAME vector space using the SAME embedding model.
    print("Embedding user query...")
    query_vector = embedding_model.encode([user_query]).tolist()

    # Search ChromaDB for the top 2 closest vectors (Nearest Neighbors)
    print("Searching vector database (ChromaDB) for matches...")
    results = collection.query(
        query_embeddings=query_vector,
        n_results=2
    )

    print("\nTop Matches Found:")
    for i in range(len(results['documents'][0])):
        doc = results['documents'][0][i]
        meta = results['metadatas'][0][i]
        distance = results['distances'][0][i] # Smaller distance = closer/more similar
        print(f"Match #{i+1} (Distance: {distance:.4f}, Source: {meta['source']}):")
        print(f"   \"{doc}\"\n")

    print("=== [6. LLM PROMPT GENERATION] Preparing context for the AI ===")
    # We stitch the retrieved facts and the question together into a prompt.
    context = "\n---\n".join(results['documents'][0])
    prompt = f"""
Use the following context to answer the user's question. If you don't know the answer, say you don't know.

Context:
{context}

Question: {user_query}
Answer:
"""
    print(prompt)

    print("=== [7. GENERATION] Querying Gemini LLM with the context ===")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not found. Please check your .env file.")
        return

    try:
        # Initialize Gemini Client (automatically picks up GEMINI_API_KEY)
        client = genai.Client()
        print("Sending prompt to gemini-2.5-flash...")
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
            )
        except Exception as primary_error:
            # Senior DE tip: If the primary model fails due to 503 high demand or rate limits,
            # we fall back to an alternative model to keep the pipeline alive.
            print(f"Primary model (gemini-2.5-flash) failed: {primary_error}")
            print("Falling back to alternative model (gemini-2.0-flash)...")
            response = client.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
            )
            
        print("\n=== AI Answer ===")
        print(response.text)
        print("=================")
    except Exception as e:
        print(f"Error querying Gemini API: {e}")

if __name__ == "__main__":
    main()

