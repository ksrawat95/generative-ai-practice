# 🧠 Generative AI & RAG Practice Repository

Welcome to my personal learning and practice repository for **Generative AI**, **Retrieval-Augmented Generation (RAG)**, and **Vector Databases**. 

As a Data Engineer, I created this repository to deeply understand how to build, scale, and monitor LLM-powered data pipelines. The code here represents hands-on implementations of core AI Data Engineering concepts.

---

## 📂 Repository Contents

### 1. RAG Pipelines (Retrieval-Augmented Generation)
* `rag_pipeline.py` - A fundamental RAG implementation that ingests standard text documents, generates vector embeddings, stores them in ChromaDB, and performs semantic search to augment LLM prompts.
* `csv_rag_pipeline.py` - An advanced RAG implementation designed specifically for tabular data. It parses structural CSV files (Customers, Orders, Products) to allow an LLM to accurately query structured enterprise data.
* `practice_rag.py` - My personal sandbox script for testing new RAG concepts, custom chunking strategies, and alternative embedding models using my own engineering notes.

### 2. Fine-Tuning & Data Prep
* `fine_tuning_prep.py` - Scripts demonstrating how to properly format and sanitize raw data into `.jsonl` structures required for fine-tuning open-source LLMs.
* `fine_tuning_dataset.jsonl` - Sample output data formatted for model training.

### 3. Data Generation & Orchestration
* `generate_csv_data.py` - A utility script to generate mock relational enterprise data (Orders, Customers, Products) for testing tabular data pipelines.
* `orchestrator_monitoring.py` - Concepts and implementations for monitoring LLM pipeline latency, token usage, and pipeline orchestration.

### 4. Knowledge Bases & Datasets
* `/knowledge_base/` - Sample unstructured text files simulating company policy and product documentation.
* `/csv_data/` - Generated structured CSV files.
* `/rag_practice_data/` - My raw markdown/text notes on Agentic Workflows, Vector Databases, and LLM Fine-tuning used to test the semantic search accuracy of my `practice_rag.py` script.

---

## 🛠️ Tech Stack Used
* **Languages:** Python
* **Vector Databases:** ChromaDB
* **AI/LLM Frameworks:** LangChain, OpenAI API / HuggingFace (depending on specific script implementations)
* **Data Processing:** Pandas, PySpark concepts

*(Note: Local virtual environments, `.env` files containing API keys, and heavy local ChromaDB SQLite files are explicitly `.gitignore`'d for security and repository cleanliness).*
