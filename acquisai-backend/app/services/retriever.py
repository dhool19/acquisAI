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
    is_protocol = "protocol" in question.lower()

    article_numbers = list(
        dict.fromkeys(
            number.lower()
            for number in re.findall(
                r"\bArticle\s+(\d+[a-z]?)\b", question, re.IGNORECASE
            )
        )
    )

    if article_numbers:
        if len(article_numbers) > 1:
            doc_filter = {
                "$or": [{"$contains": f"Article {num}"} for num in article_numbers]
            }
        else:
            doc_filter = {"$contains": f"Article {article_numbers[0]}"}

        print(f"RUNNING SMART FILTER FOR: {article_numbers}")

        if is_protocol:
            print("DETECTED PROTOCOL")
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=n_results,
                where={"file_name": "EU Treaty – Protocols (Detailed Rules).pdf"},
                where_document=doc_filter,
                include=["documents", "metadatas"],
            )
        else:
            print("DETECTED MAIN TREATY")
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=n_results,
                where={"file_name": "EU Treaty – Main Text (Lisbon Treaty).pdf"},
                where_document=doc_filter,
                include=["documents", "metadatas"],
            )

        if not results["documents"] or not results["documents"][0]:
            print(
                "FILTER FAILED OR RETURNED EMPTY - FALLING BACK TO GLOBAL FILTERED SEARCH"
            )
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=n_results,
                where_document=doc_filter,
                include=["documents", "metadatas"],
            )

            if not results["documents"] or not results["documents"][0]:
                print(
                    "GLOBAL FILTER FAILED - FALLING BACK TO UNFILTERED SEMANTIC SEARCH"
                )
                results = collection.query(
                    query_embeddings=[question_embedding],
                    n_results=n_results,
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

    if results and "documents" in results and results["documents"]:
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

    def sort_key(chunk):
        page = chunk.get("page_number")
        if isinstance(page, int):
            return page
        return 9999

    chunks.sort(key=sort_key)

    return chunks
