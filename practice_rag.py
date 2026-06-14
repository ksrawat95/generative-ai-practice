import chromadb
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import json
from google import genai


load_dotenv() # This secretly loads the HF_TOKEN into your environment!

def main():
    DB_PATH = "practice_chroma_db"
    raw_documents = {}
    PRACTICE_DATA_DIR = r"C:\Users\KUNDAN\.gemini\antigravity\scratch\rag_practice_data"
    
    
    print(f"\nFILES ARE: {os.listdir(PRACTICE_DATA_DIR)}")
    for filename in os.listdir(PRACTICE_DATA_DIR):
        filepath = os.path.join(PRACTICE_DATA_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            raw_documents[filename] = f.read()
    
    print(f"\nNo of doc read -> {len(raw_documents)}")

    # Create the chunking machine!
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # Max characters per chunk
        chunk_overlap=50,   # Let the chunks overlap slightly so we don't cut a sentence in half!
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = []
    metadatas = []

    for filename,raw_text in raw_documents.items():
        file_chunks = text_splitter.split_text(raw_text)
        for perchunk in file_chunks:
            chunks.append(perchunk)
            metadatas.append({"source": filename})
    
    
    if len(chunks) == len(metadatas):
        print("Chunks cooked successfully")
    else:
        print("problem with chunk")
        exit()

    embeddings  = SentenceTransformer("all-MiniLM-L6-v2").encode(chunks).tolist()
    chunk_ids = [f"id_{i}" for i in range(len(chunks))]


    print(f"\nDB PATH {DB_PATH}")
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    collection = chroma_client.get_or_create_collection(name="practice_knowledge",metadata={"hnsw:space": "cosine"})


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
    You are an AI Data Engineering Expert. Answer the user's question using ONLY the retrieved context below. 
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