import re
import chromadb
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from functools import lru_cache
from rank_bm25 import BM25Okapi

from app.core.config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_TOP_K,
    PROTOCOL_FILE,
    MAIN_TREATY_FILE,
)

model = SentenceTransformer(EMBEDDING_MODEL_NAME)
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)


def _has_results(results) -> bool:
    return bool(
        results
        and results.get("documents")
        and results["documents"]
        and results["documents"][0]
    )


def _query(question_embedding, n_results, where=None, where_document=None):
    kwargs = dict(
        query_embeddings=[question_embedding],
        n_results=n_results,
        include=["documents", "metadatas"],
    )
    if where is not None:
        kwargs["where"] = where
    if where_document is not None:
        kwargs["where_document"] = where_document
    return collection.query(**kwargs)


def _tokenize(text):
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def _load_keyword_index():
    records = collection.get(include=["documents", "metadatas"])
    documents = records["documents"]
    if not documents:
        return records, None
    return records, BM25Okapi([_tokenize(text) for text in documents])


def _hybrid_query(question, question_embedding, n_results):
    candidate_limit = max(20, n_results)
    vector = _query(question_embedding, candidate_limit)
    records, keyword_index = _load_keyword_index()

    candidates = {}
    scores = defaultdict(float)

    def add_candidate(chunk_id, document, metadata, rank):
        candidates[chunk_id] = (document, metadata)
        scores[chunk_id] += 1 / (60 + rank)

    if _has_results(vector):
        for rank, (chunk_id, document, metadata) in enumerate(
            zip(vector["ids"][0], vector["documents"][0], vector["metadatas"][0]),
            start=1,
        ):
            add_candidate(chunk_id, document, metadata, rank)

    if keyword_index is not None:
        keyword_scores = keyword_index.get_scores(_tokenize(question))
        matching_indexes = [i for i, score in enumerate(keyword_scores) if score > 0]
        ranked_indexes = sorted(
            matching_indexes, key=keyword_scores.__getitem__, reverse=True
        )

        for rank, i in enumerate(ranked_indexes[:candidate_limit], start=1):
            add_candidate(
                records["ids"][i],
                records["documents"][i],
                records["metadatas"][i],
                rank,
            )

    ranked_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:n_results]

    return {
        "ids": [ranked_ids],
        "documents": [[candidates[chunk_id][0] for chunk_id in ranked_ids]],
        "metadatas": [[candidates[chunk_id][1] for chunk_id in ranked_ids]],
    }


def _find_article_chunks(article_numbers, target_file, n_results):
    records, _ = _load_keyword_index()
    documents = []
    metadatas = []
    selected_ids = set()

    for number in article_numbers:
        heading = re.compile(
            rf"^[ \t]*Article[ \t]+{re.escape(number)}[ \t]*$",
            re.IGNORECASE | re.MULTILINE,
        )

        for chunk_id, text, metadata in zip(
            records["ids"], records["documents"], records["metadatas"]
        ):
            if metadata.get("file_name") != target_file:
                continue
            if not heading.search(text):
                continue

            if chunk_id not in selected_ids:
                selected_ids.add(chunk_id)
                documents.append(text)
                metadatas.append(metadata)
            break

        if len(documents) >= n_results:
            break

    return {"documents": [documents], "metadatas": [metadatas]}


def _query_protocol_articles(article_numbers, protocol_number, n_results):
    records = collection.get(
        where={
            "$and": [
                {"file_name": PROTOCOL_FILE},
                {"protocol_number": protocol_number},
            ]
        },
        include=["documents", "metadatas"],
    )

    documents = []
    metadatas = []

    for article_number in article_numbers:
        heading = re.compile(
            rf"^[ \t]*Article[ \t]+{re.escape(article_number)}[ \t]*$",
            re.IGNORECASE | re.MULTILINE,
        )

        for document, metadata in zip(records["documents"], records["metadatas"]):
            if heading.search(document):
                documents.append(document)
                metadatas.append(metadata)
                break

        if len(documents) >= n_results:
            break

    return {"documents": [documents], "metadatas": [metadatas]}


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

    protocol_match = re.search(
        r"\bprotocol\s+(?:(?:no\.?|number)\s*)?(\d+)\b",
        question,
        re.IGNORECASE,
    )

    is_teu_equivalence_query = (
        re.search(r"\btable\s+of\s+equivalences\b", question, re.IGNORECASE)
        and re.search(r"\bTEU\b", question, re.IGNORECASE)
        and not re.search(r"\bTFEU\b", question, re.IGNORECASE)
    )

    protocol_article_pairs = list(
        dict.fromkeys(
            (article.lower(), int(protocol))
            for article, protocol in re.findall(
                r"\barticle\s+(\d+[a-z]?)\b\s+(?:in|of|under)\s+"
                r"protocol\s+(?:(?:no\.?|number)\s*)?(\d+)\b",
                question,
                re.IGNORECASE,
            )
        )
    )

    if is_teu_equivalence_query:
        results = _query(
            question_embedding,
            n_results,
            where={
                "$and": [
                    {"file_name": "EU Treaty – Annexes (Lists & Technical Data).pdf"},
                    {"page_number": 1},
                ]
            },
        )

    elif protocol_article_pairs:
        results = {"documents": [[]], "metadatas": [[]]}

        for article, protocol in protocol_article_pairs[:n_results]:
            match = _query_protocol_articles(
                article_numbers=[article],
                protocol_number=protocol,
                n_results=1,
            )
            results["documents"][0].extend(match["documents"][0])
            results["metadatas"][0].extend(match["metadatas"][0])

    elif article_numbers and protocol_match:
        results = _query_protocol_articles(
            article_numbers=article_numbers,
            protocol_number=int(protocol_match.group(1)),
            n_results=n_results,
        )
    elif article_numbers:
        target_file = PROTOCOL_FILE if is_protocol else MAIN_TREATY_FILE
        results = _find_article_chunks(
            article_numbers=article_numbers,
            target_file=target_file,
            n_results=n_results,
        )
    else:
        results = _hybrid_query(question, question_embedding, n_results)

    chunks = []
    if _has_results(results):
        for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
            chunks.append(
                {
                    "text": document,
                    "source": metadata.get("source", "unknown"),
                    "file_name": metadata.get("file_name", "unknown"),
                    "page_number": metadata.get("page_number", "unknown"),
                    **{
                        key: metadata[key]
                        for key in ("page_start", "page_end")
                        if key in metadata
                    },
                    "chunk_index": metadata.get("chunk_index", "unknown"),
                    "provision_id": metadata.get("provision_id", "unknown"),
                }
            )

    def sort_key(chunk):
        page = chunk.get("page_number")
        if isinstance(page, int):
            return page
        return 9999

    if article_numbers:
        chunks.sort(key=sort_key)

    return chunks
