# AcquisAI

AcquisAI is a Retrieval-Augmented Generation (RAG) application that allows users to interact with EU treaties, protocols, and legal documents using natural language.

The platform combines semantic search, vector embeddings, and OpenAI-powered response generation to deliver accurate, context-aware answers grounded in uploaded documents.

Users can ask questions through a React frontend, while the FastAPI backend retrieves the most relevant document chunks from a vector database before generating a final AI response.

![AcquisAI Interface](acquisa-ai-interface.png)

# Features

* Upload a text-based PDF and ask questions within that document.
* Look up numbered articles and distinguish provisions with the same article number in different protocols.
* Search by topic using BM25 keyword search and semantic vector search.
* Get numbered citations such as [1], with filenames and PDF page numbers.
* Evaluate retrieval, answer grounding, and citation coverage with the included test suite.

# Tech Stack

## Backend

FastAPI, ChromaDB, Sentence Transformers, OpenAI API, pdfplumber

## Frontend

React, Vite, CSS

## CI/CD

This project uses Jenkins for Continuous Integration and Continuous Deployment (CI/CD).

# RAG Architecture

This project follows a RAG architecture.

![Architecture Diagram](architecture-diagram.png)

## 1. Indexing Pipeline

The indexing pipeline runs once when documents are uploaded.

### Steps

1. Extract text from PDFs
2. Split text into chunks
3. Generate embeddings for each chunk
4. Store embeddings inside ChromaDB
5. Build semantic search index

## 2. Query Pipeline

The query pipeline runs for every user question.

### Steps

1. User asks a question and optionally selects an uploaded PDF
2. Backend searches the selected PDF or the bundled treaty collection
3. Exact lookup or BM25 and vector search retrieves relevant passages
4. Duplicate passages are removed before building the prompt
5. OpenAI drafts and reviews the answer using the retrieved passages
6. API returns the answer with numbered citations and PDF pages

# Project Setup

1. Navigate to backend ```acquisai-backend``` and create and activate a Python virtual environment.

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy ```.env.example``` to ```.env``` in the backend directory and add your OpenAI API key.

## Run the backend

1. Ingest the data by running the following command:

```bash
python ingest.py
```

2. Run Backend Server. The backend will run at ```http://localhost:8000```

```bash
uvicorn app.main:app --reload
```

# Run the frontend

1. Navigate to frontend directory ```acquisai-frontend``` and install dependencies:

```bash
npm install
```

2. Copy ```.env.example``` to ```.env``` in the frontend directory and add the backend URL.

3. Start Frontend. Frontend will run at ```http://localhost:5173```.

```bash
npm run dev
```

# API Endpoint

### Request body
```json
{
  "question": "What does Article 38 TFEU say about agriculture and fisheries?",
  "document_id": "upload_<id-returned-by-upload>"
}
```

### Response

```json
{
    "question": "What does Article 38 TFEU say about agriculture and fisheries?",
    "answer": "Article 38 TFEU states that the Union shall define and implement a common agriculture and fisheries policy. It provides that the internal market shall extend to agriculture, fisheries, and trade in agricultural products, where \"agricultural products\" means products of the soil, stockfarming, fisheries, and first-stage processing directly related to these products. References to the common agricultural policy or to agriculture, and the use of the term \"agricultural,\" shall also be understood as referring to fisheries, considering the specific characteristics of this sector. Furthermore, except as otherwise provided in Articles 39 to 44, the rules for the establishment and functioning of the internal market shall apply to agricultural products. The products subject to Articles 39 to 44 are listed in Annex I. Finally, the operation and development of the internal market for agricultural products must be accompanied by the establishment of a common agricultural policy [1].",
    "sources": [
        {
            "source_id": "1",
            "file_name": "CELEX_12012E_TXT_en_TXT.pdf",
            "pages": [
                16
            ]
        }
    ]
}
```

# How Retrieval Works

## Step 1: Document Processing

The ingestion script uses `pdfplumber` to extract text from each PDF page. It skips pages without extractable text and removes blank lines and Official Journal reference lines. The cleaned pages are then concatenated into a single text string for each document. The script records the character offsets of each page so it can associate a chunk with the PDF page on which it begins.

## Step 2: Text Chunking

The system identifies candidate split points using article headings. It groups consecutive sections into chunks with a target size of approximately 3,500 characters. A section that exceeds this target remains intact. Chunks can therefore contain multiple articles or span multiple pages. The chunking process uses no sliding-window overlap.

## Step 3: Embedding Generation and Vector Storage

Each chunk is converted into vector embeddings using Sentence Transformers. The system stores each embedding in a persistent ChromaDB collection along with the original chunk text and its metadata. Each record includes a unique chunk identifier, the source filename and path, the starting PDF page when it can be located, the chunk index, and a provision identifier.

## Step 5: Semantic Retrieval

The system embeds the question using the same model used for document chunks. ChromaDB retrieves similar passages, applying a document and article-text filter when an article number is specified. If the filtered search finds no matches, the system broadens the search.

## Step 6: Response Generation

The language model uses the retrieved passages to generate an answer with citations such as `[S1]` and `[S2]`. The API maps each cited reference to its PDF filename and available page number.

# License

This project is intended for educational and research purposes.
