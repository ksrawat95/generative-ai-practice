# Generative AI Practice

## Project Overview
This repository serves as a hands-on learning and practice environment for building, scaling, and monitoring Generative AI, Retrieval-Augmented Generation (RAG), and Vector Database pipelines. It showcases practical implementations of LLM-powered applications designed to process both unstructured text documents and structured tabular data.

## Tech Stack
- **Python**: Core programming language.
- **ChromaDB**: Vector database for storing and querying document embeddings.
- **LangChain / OpenAI API / HuggingFace**: LLM framework and orchestration.
- **Pandas**: Data manipulation and preprocessing for CSV datasets.

## Key Implementation Details
- **RAG Pipelines**:
  - `rag_pipeline.py`: A standard RAG pipeline that ingests, chunks, and embeds text documents into ChromaDB for semantic search.
  - `csv_rag_pipeline.py`: An advanced RAG implementation designed for querying structured, relational CSV tables (Customers, Orders, Products).
  - `practice_rag.py`: Sandbox environment for exploring alternative chunking strategies and embedding models.
- **Fine-Tuning Prep**:
  - `fine_tuning_prep.py` & `fine_tuning_dataset.jsonl`: Scripts to structure and format raw data into training datasets.
- **Monitoring & Generation**:
  - `orchestrator_monitoring.py`: Monitoring tools for LLM latency, token counts, and pipeline execution.
  - `generate_csv_data.py`: Simulates relational database data for testing RAG pipelines.
