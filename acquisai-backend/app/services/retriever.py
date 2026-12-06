import re
import chromadb
from sentence_transformers import SentenceTransformer

from app.core.config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_TOP_K,
)

model = SentenceTransformer(EMBEDDING_MODEL_NAME)
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)


def retrieve_context(question: str, n_results: int = RETRIEVAL_TOP_K):
    question_embedding = model.encode(question).tolist()
    article_match = re.search(r"Article\s+(\d+)", question, re.IGNORECASE)
    is_protocol = "protocol" in question.lower()

    if article_match:
        target_article = f"Article {article_match.group(1)}"
        print(f"RUNNING SMART FILTER: {target_article}")

        if is_protocol:
            print("DETECTED PROTOCOL")
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=n_results,
                where={"file_name": "EU Treaty – Protocols (Detailed Rules).pdf"},
                where_document={"$contains": target_article},
                include=["documents", "metadatas"],
            )
        else:
            print("DETECTED MAIN TREATY")
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=n_results,
                where={"file_name": "EU Treaty – Main Text (Lisbon Treaty).pdf"},
                where_document={"$contains": target_article},
                include=["documents", "metadatas"],
            )

        if not results["documents"][0]:
            print("FILTER FAILED FALLING BACK TO GLOBAL SEARCH")
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=n_results,
                where_document={"$contains": target_article},
                include=["documents", "metadatas"],
            )
    else:
        print("RUNNING NORMAL SEARCH")
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=n_results,
            include=["documents", "metadatas"],
        )

    chunks = []

    for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(
            {
                "text": document,
                "source": metadata.get("source", "unknown"),
                "file_name": metadata.get("file_name", "unknown"),
                "page_number": metadata.get("page_number", "unknown"),
                "chunk_index": metadata.get("chunk_index", "unknown"),
            }
        )

    return chunks
