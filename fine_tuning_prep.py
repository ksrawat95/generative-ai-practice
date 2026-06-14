import json
import re
from transformers import AutoTokenizer

# ---------------------------------------------------------
# SENIOR DE NOTE:
# Traditional pipeline: Ingest SQL -> Clean nulls -> Write to Lakehouse
# AI DE pipeline: Ingest Conversations -> Redact PII -> Tokenize -> Write to JSONL
# ---------------------------------------------------------

# Let's simulate raw data you'd pull from a SQL database (e.g. customer support chats)
RAW_SQL_DATABASE_RECORDS = [
    {
        "chat_id": 101,
        "customer_query": "Hello, my email is john.doe@example.com. I want to cancel my SaaSify subscription.",
        "support_reply": "Hi John. I can help with that. Your subscription has been cancelled.",
        "rating": 5
    },
    {
        "chat_id": 102,
        "customer_query": "Is there a direct integration with Databricks? My phone number is 555-0199.",
        "support_reply": "Yes! SaaSify version 4.2 supports direct exporting to Databricks Lakehouse tables.",
        "rating": 5
    },
    {
        "chat_id": 103,
        "customer_query": "ugh your software is garbage.", # Bad conversation, we want to filter this out!
        "support_reply": "I am sorry to hear that. How can I help?",
        "rating": 1
    },
    {
        "chat_id": 104,
        "customer_query": "What are the features of version 4.2?",
        "support_reply": "It includes Auto-schema inference, REST API generation, built-in OAuth2 authentication, and Databricks integration.",
        "rating": 4
    }
]

# Output file path
OUTPUT_JSONL_FILE = "fine_tuning_dataset.jsonl"

def clean_pii(text: str) -> str:
    """
    Plain English: Clean personal data. You cannot feed customer emails or phone numbers to public models!
    Technical term: PII Redaction (Personally Identifiable Information).
    """
    # Regex to redact emails
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '[REDACTED_EMAIL]', text)
    # Regex to redact phone numbers (matches 555-0199 and 555-555-0199 and 5555550199)
    text = re.sub(r'\b(?:\d{3}-)?\d{3}-\d{4}\b|\b\d{10}\b', '[REDACTED_PHONE]', text)
    return text

def main():
    print("=== [1. INGESTION] Loading support logs ===")
    print(f"Loaded {len(RAW_SQL_DATABASE_RECORDS)} raw database records.")

    print("\n=== [2. TRANSFORM & CLEAN] Filtering and redacting PII ===")
    cleaned_records = []
    
    # Initialize the tokenizer (already installed in venv) to count tokens
    # We use a standard llama/bert tokenizer to estimate token lengths
    print("Loading tokenizer for token estimation...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    for record in RAW_SQL_DATABASE_RECORDS:
        print(f"\nProcessing Chat ID: {record['chat_id']}")
        
        # Quality Filter: Skip chats with poor rating or short queries (garbage in, garbage out)
        if record['rating'] <= 2:
            print(f"   --> [FILTERED OUT]: Rating too low ({record['rating']}). We only train AI on good support chats.")
            continue
            
        # Clean PII
        clean_query = clean_pii(record['customer_query'])
        clean_reply = clean_pii(record['support_reply'])
        
        print(f"   Original Query: '{record['customer_query']}'")
        print(f"   Cleaned Query:  '{clean_query}'")

        # Format into ChatML JSONL format (System, User, Assistant messages)
        # This is the standard format accepted by OpenAI, Gemini, and LLaMA fine-tuning APIs.
        formatted_entry = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant support agent for SaaSify."
                },
                {
                    "role": "user",
                    "content": clean_query
                },
                {
                    "role": "assistant",
                    "content": clean_reply
                }
            ]
        }
        
        # Token Count Validation: LLMs have a maximum limit for fine-tuning context length (e.g. 512 or 2048 tokens).
        # We need to measure the tokens of our prompt beforehand.
        full_text_to_tokenize = f"System: {formatted_entry['messages'][0]['content']} User: {clean_query} Assistant: {clean_reply}"
        tokens = tokenizer.encode(full_text_to_tokenize)
        token_count = len(tokens)
        
        print(f"   Token count: {token_count} tokens")
        
        # Guardrail check
        if token_count > 100:  # In real life, this threshold would be 1024 or 2048
            print("   --> [FILTERED OUT]: Sample exceeds maximum token length limit.")
            continue

        cleaned_records.append(formatted_entry)
        print("   --> [ACCEPTED] Added to training queue.")

    print("\n=== [3. EXPORT] Writing to JSON Lines format ===")
    # Plain English: JSONL means every line in the file is a separate JSON object.
    # LLM training frameworks read files line-by-line so they don't have to load the entire database into memory.
    with open(OUTPUT_JSONL_FILE, 'w', encoding='utf-8') as f:
        for entry in cleaned_records:
            f.write(json.dumps(entry) + '\n')
            
    print(f"Dataset successfully created: {OUTPUT_JSONL_FILE}")
    print("First line preview of JSONL file:")
    with open(OUTPUT_JSONL_FILE, 'r') as f:
        print(f.readline().strip())

if __name__ == "__main__":
    main()
