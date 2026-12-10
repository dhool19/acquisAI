import re
import chromadb
from collections import defaultdict
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from app.core.config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_TOP_K,
    TEU_DOCUMENT_ID,
    TFEU_DOCUMENT_ID,
    EQUIVALENCE_TABLE_FILE,
    DOCUMENT_PART_MAIN,
    PASSAGE_TYPE_EQUIVALENCE,
)

model = SentenceTransformer(EMBEDDING_MODEL_NAME)
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)


def _default_collection():
    """Bundled collection used when callers dont pass one."""
    return client.get_or_create_collection(name=COLLECTION_NAME)


_ARTICLE_RE = re.compile(r"\b(?:article|art\.?)\s+(\d+[a-z]?)\b", re.IGNORECASE)
_PROTOCOL_RE = re.compile(
    r"\bprotocol\s+(?:(?:no\.?|number)\s*)?(\d+|[ivxlcdm]+)\b", re.IGNORECASE
)
_PAIR_RE = re.compile(
    r"\b(?:article|art\.?)\s+(\d+[a-z]?)\b"
    r"(?:\s*(?:,|in|of|under)\s*)"
    r"(?:protocol\s+(?:(?:no\.?|number)\s*)?(\d+|[ivxlcdm]+)\b)",
    re.IGNORECASE,
)
_EQUIVALENCE_RE = re.compile(
    r"\b(?:table\s+of\s+equivalences?|equivalence\s+table|"
    r"correlation\s+table|correspondence\s+table)\b",
    re.IGNORECASE,
)
_TEU_RE = re.compile(r"\b(?:teu|treaty\s+on\s+european\s+union)\b", re.IGNORECASE)
_TFEU_RE = re.compile(
    r"\b(?:tfeu|treaty\s+on\s+the\s+functioning\s+of\s+the\s+european\s+union)\b",
    re.IGNORECASE,
)

_ROMAN = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
    "xiii": 13,
    "xiv": 14,
    "xv": 15,
    "xvi": 16,
    "xvii": 17,
    "xviii": 18,
    "xix": 19,
    "xx": 20,
    "xxi": 21,
    "xxii": 22,
    "xxiii": 23,
    "xxiv": 24,
    "xxv": 25,
    "xxvi": 26,
    "xxvii": 27,
    "xxviii": 28,
    "xxix": 29,
    "xxx": 30,
    "xxxi": 31,
    "xxxii": 32,
    "xxxiii": 33,
    "xxxiv": 34,
    "xxxv": 35,
    "xxxvi": 36,
    "xxxvii": 37,
}


def _to_protocol_number(value: str):
    value = value.strip().lower()
    if value.isdigit():
        return int(value)
    return _ROMAN.get(value)


def _has_results(results) -> bool:
    return bool(
        results
        and results.get("documents")
        and results["documents"]
        and results["documents"][0]
    )


def _tokenize(text):
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def _discover_document_ids() -> dict:
    """Best-effort discovery of TEU/TFEU document_ids from the bundled collection."""
    discovered = {"teu": TEU_DOCUMENT_ID, "tfeu": TFEU_DOCUMENT_ID}
    if discovered["teu"] and discovered["tfeu"]:
        return discovered

    records = _default_collection().get(include=["metadatas"])
    ids = {m.get("document_id") for m in records["metadatas"] if m.get("document_id")}

    def _find(*needles):
        for doc_id in sorted(ids):
            lowered = doc_id.lower()
            if all(n in lowered for n in needles):
                return doc_id
        return None

    if not discovered["teu"]:
        discovered["teu"] = _find("teu") or _find("european union")
    if not discovered["tfeu"]:
        discovered["tfeu"] = _find("tfeu") or _find("functioning")
    return discovered


def _resolve_document_scope(question, document_id=None):
    if document_id:
        return document_id

    mentions_teu = _TEU_RE.search(question) is not None
    mentions_tfeu = _TFEU_RE.search(question) is not None
    if mentions_teu == mentions_tfeu:
        return None

    ids = _discover_document_ids()
    return ids["teu"] if mentions_teu else ids["tfeu"]


def _query(collection, question_embedding, n_results, where=None):
    kwargs = dict(
        query_embeddings=[question_embedding],
        n_results=n_results,
        include=["documents", "metadatas"],
    )
    if where is not None:
        kwargs["where"] = where
    return collection.query(**kwargs)


def _get_by_metadata(collection, where, limit):
    records = collection.get(where=where, include=["documents", "metadatas"])
    return {
        "documents": [records["documents"][:limit]],
        "metadatas": [records["metadatas"][:limit]],
    }


def _find_articles(collection, article_numbers, document_id, n_results):
    documents, metadatas, seen = [], [], set()
    for number in article_numbers:
        records = None
        for where in (
            {
                "$and": [
                    {"document_id": document_id},
                    {"article_number": number},
                    {"document_part": DOCUMENT_PART_MAIN},
                ]
            },
            {"$and": [{"document_id": document_id}, {"article_number": number}]},
        ):
            records = collection.get(where=where, include=["documents", "metadatas"])
            if records["documents"]:
                break
        for doc, meta in zip(records["documents"], records["metadatas"]):
            key = (meta.get("document_id"), meta.get("chunk_index"))
            if key in seen:
                continue
            seen.add(key)
            documents.append(doc)
            metadatas.append(meta)
            if len(documents) >= n_results:
                break
        if len(documents) >= n_results:
            break

    if documents:
        combined = sorted(
            zip(documents, metadatas),
            key=lambda pair: pair[1].get("page_start", 9999),
        )
        documents = [d for d, _ in combined][:n_results]
        metadatas = [m for _, m in combined][:n_results]

    return {"documents": [documents], "metadatas": [metadatas]}


def _find_protocol_articles(
    collection, article_numbers, protocol_number, document_id, n_results
):
    documents, metadatas, seen = [], [], set()
    for number in article_numbers:
        where = {
            "$and": [
                {"document_id": document_id},
                {"protocol_number": protocol_number},
                {"article_number": number},
            ]
        }
        records = collection.get(where=where, include=["documents", "metadatas"])
        for doc, meta in zip(records["documents"], records["metadatas"]):
            key = (meta.get("document_id"), meta.get("chunk_index"))
            if key in seen:
                continue
            seen.add(key)
            documents.append(doc)
            metadatas.append(meta)
            if len(documents) >= n_results:
                break
        if len(documents) >= n_results:
            break
    return {"documents": [documents], "metadatas": [metadatas]}


def _find_ambiguous_articles(collection, article_numbers):
    matches = []
    for number in article_numbers:
        records = collection.get(
            where={"article_number": number}, include=["metadatas"]
        )
        found = {}
        for meta in records["metadatas"]:
            key = (meta.get("document_id"), meta.get("protocol_number"))
            found.setdefault(key, meta.get("provision_id", number))
        for (document_id, protocol_number), provision_id in found.items():
            matches.append(
                {
                    "article_number": number,
                    "document_id": document_id,
                    "protocol_number": protocol_number,
                    "provision_id": provision_id,
                }
            )
    return matches


@lru_cache(maxsize=16)
def _load_keyword_index(collection_name, document_id=None):
    coll = client.get_or_create_collection(name=collection_name)
    where = {"document_id": document_id} if document_id else None
    records = coll.get(where=where, include=["documents", "metadatas"])
    documents = records["documents"]
    if not documents:
        return records, None
    return records, BM25Okapi([_tokenize(text) for text in documents])


def _hybrid_query(
    collection, question, question_embedding, n_results, document_id=None
):
    candidate_limit = max(20, n_results)
    where = {"document_id": document_id} if document_id else None
    vector = _query(collection, question_embedding, candidate_limit, where=where)
    records, keyword_index = _load_keyword_index(collection.name, document_id)

    candidates, scores = {}, defaultdict(float)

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
        ranked = sorted(
            (i for i, s in enumerate(keyword_scores) if s > 0),
            key=keyword_scores.__getitem__,
            reverse=True,
        )
        for rank, i in enumerate(ranked[:candidate_limit], start=1):
            add_candidate(
                records["ids"][i],
                records["documents"][i],
                records["metadatas"][i],
                rank,
            )

    ranked_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:n_results]
    return {
        "ids": [ranked_ids],
        "documents": [[candidates[cid][0] for cid in ranked_ids]],
        "metadatas": [[candidates[cid][1] for cid in ranked_ids]],
    }


def retrieve_context(
    question: str,
    n_results: int = RETRIEVAL_TOP_K,
    document_id: str = None,
    collection=None,
):
    active = collection or _default_collection()
    question_embedding = model.encode(question).tolist()

    article_numbers = list(
        dict.fromkeys(number.lower() for number in _ARTICLE_RE.findall(question))
    )

    protocol_match = _PROTOCOL_RE.search(question)
    protocol_number = (
        _to_protocol_number(protocol_match.group(1)) if protocol_match else None
    )

    protocol_article_pairs = list(
        dict.fromkeys(
            (article.lower(), _to_protocol_number(protocol))
            for article, protocol in _PAIR_RE.findall(question)
        )
    )

    is_equivalence_query = (
        bool(_EQUIVALENCE_RE.search(question))
        and bool(_TEU_RE.search(question))
        and not bool(_TFEU_RE.search(question))
    )

    scope = _resolve_document_scope(question, document_id)

    is_upload_query = False
    if scope:
        check = active.get(
            where={"$and": [{"document_id": scope}, {"is_upload": True}]}, limit=1
        )
        is_upload_query = bool(check["ids"])

    results = None

    if is_equivalence_query and not document_id:
        tagged = _get_by_metadata(
            active, {"passage_type": PASSAGE_TYPE_EQUIVALENCE}, n_results
        )
        if _has_results(tagged):
            results = tagged
        else:
            results = _query(
                active,
                question_embedding,
                n_results,
                where={"file_name": EQUIVALENCE_TABLE_FILE},
            )

    elif protocol_article_pairs:
        if scope is None:
            options = _find_ambiguous_articles(
                active, [a for a, _ in protocol_article_pairs]
            )
            scoped_options = [
                o
                for o in options
                if o["protocol_number"] in {p for _, p in protocol_article_pairs}
            ]
            distinct_docs = {o["document_id"] for o in scoped_options}
            if len(distinct_docs) > 1:
                return [
                    {
                        "needs_clarification": True,
                        "reason": "article_in_multiple_documents",
                        "options": scoped_options,
                    }
                ]
            if distinct_docs:
                scope = distinct_docs.pop()

        results = {"documents": [[]], "metadatas": [[]]}
        for article, protocol in protocol_article_pairs[:n_results]:
            match = _find_protocol_articles(
                active, [article], protocol, scope, n_results=1
            )
            results["documents"][0].extend(match["documents"][0])
            results["metadatas"][0].extend(match["metadatas"][0])

    elif article_numbers and protocol_number is not None:
        if scope is None:
            options = _find_ambiguous_articles(active, article_numbers)
            scoped_options = [
                o for o in options if o["protocol_number"] == protocol_number
            ]
            distinct_docs = {o["document_id"] for o in scoped_options}
            if len(distinct_docs) > 1:
                return [
                    {
                        "needs_clarification": True,
                        "reason": "article_in_multiple_documents",
                        "options": scoped_options,
                    }
                ]
            if distinct_docs:
                scope = distinct_docs.pop()
        results = _find_protocol_articles(
            active, article_numbers, protocol_number, scope, n_results
        )

    elif article_numbers:
        if scope is None:
            options = _find_ambiguous_articles(active, article_numbers)
            distinct = {(o["document_id"], o["protocol_number"]) for o in options}
            if len(distinct) > 1:
                return [
                    {
                        "needs_clarification": True,
                        "reason": "article_in_multiple_provisions",
                        "options": options,
                    }
                ]
            if distinct:
                scope = distinct.pop()[0]
        results = _find_articles(active, article_numbers, scope, n_results)

    else:
        results = _hybrid_query(
            active, question, question_embedding, n_results, document_id=scope
        )

    if not _has_results(results):
        results = _hybrid_query(
            active, question, question_embedding, n_results, document_id=scope
        )

    chunks = []
    if _has_results(results):
        for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
            if is_upload_query and not metadata.get("is_upload"):
                continue
            chunks.append(
                {
                    "text": document,
                    "source": metadata.get("source", "unknown"),
                    "document_id": metadata.get("document_id", "unknown"),
                    "file_name": metadata.get("file_name", "unknown"),
                    "page_number": metadata.get("page_number", "unknown"),
                    **{
                        k: metadata[k]
                        for k in ("page_start", "page_end")
                        if k in metadata
                    },
                    "chunk_index": metadata.get("chunk_index", "unknown"),
                    "provision_id": metadata.get("provision_id", "unknown"),
                }
            )

    if article_numbers:
        chunks.sort(
            key=lambda c: (
                c["page_number"] if isinstance(c["page_number"], int) else 9999
            )
        )

    return chunks
