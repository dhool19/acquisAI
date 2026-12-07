# AcquisAI

AcquisAI is a Retrieval-Augmented Generation (RAG) application that allows users to interact with EU treaties, protocols, and legal documents using natural language.

The platform combines semantic search, vector embeddings, and OpenAI-powered response generation to deliver accurate, context-aware answers grounded in uploaded documents.

Users can ask questions through a React frontend, while the FastAPI backend retrieves the most relevant document chunks from a vector database before generating a final AI response.

---

# Features

* Upload and index PDF documents
* Semantic document search using embeddings
* AI-generated contextual answers
* Source citations with page references

---

# Tech Stack

## Backend

FastAPI, ChromaDB, Sentence Transformers, OpenAI API, pdfplumber

## Frontend

React, Vite, CSS

## CI/CD
This project uses Jenkins for Continuous Integration and Continuous Deployment (CI/CD).

---

# RAG Architecture

This project follows a Retrieval-Augmented Generation (RAG) architecture.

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

1. User submits a question
2. Question is converted into an embedding vector
3. Semantic search retrieves the most relevant chunks
4. Retrieved chunks are added into the prompt
5. OpenAI generates the grounded response
6. Sources and citations are returned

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

---

# 🔌 API Endpoint

## Ask Question

### Endpoint

```http
POST /ask
```

### Request Body

```json
{
  "question": "What principles govern EU competences and how are they applied?"
}
```

### Response

```json
{
  "question": "What principles govern EU competences and how are they applied?",
  "answer": "The principles governing EU competences are based on the limits of powers conferred on the institutions by the Treaties,",
  "sources": [
    {
      "file_name": "EU Treaty – Protocols (Detailed Rules).pdf",
      "pages": [
        73
      ]
    },
    {
      "file_name": "EU Treaty – Main Text (Lisbon Treaty).pdf",
      "pages": [
        10,
        13,
        20
      ]
    },
    {
      "file_name": "EU Treaty – Declarations (Interpretations).pdf",
      "pages": [
        11
      ]
    }
  ]
}
```

---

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

# Sample Questions for Testing

Use the following example questions to test the RAG pipeline and semantic retrieval system:

```text
What rights are recognized by the Union under Article 6?

What principles govern EU competences and how are they applied?

How does the EU balance powers between Member States and itself?

What is stated about human dignity in the treaty?

Explain proportionality in the EU context.

```

# License

This project is intended for educational and research purposes.

---