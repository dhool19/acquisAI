import os
import re
import uuid
import shutil
import tempfile
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.prompts import build_rag_prompt, build_review_prompt
from app.core.config import DATA_PATH, RETRIEVAL_TOP_K
from app.services.openai_service import generate_answer
from app.services.retriever import retrieve_context
from ingest import ingest_pdf, get_collection

router = APIRouter()


class QuestionRequest(BaseModel):
    """
    Request body expected by the /ask endpoint.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
    )
    document_id: str | None = None


def is_small_talk(question: str) -> bool:
    """
    Check whether the user entered a simple greeting.
    Small-talk questions do not need document retrieval.
    """

    normalized_question = question.lower().strip()

    small_talk_questions = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you",
        "bye",
    }

    return normalized_question in small_talk_questions


def get_page_numbers(
    chunk: dict,
) -> List[int]:
    """
    Return all pages covered by a retrieved chunk.

    It supports both:
    - Old metadata using page_number
    - New metadata using page_start and page_end
    """

    page_start = chunk.get("page_start")
    page_end = chunk.get("page_end")

    if isinstance(page_start, int) and isinstance(page_end, int):
        return list(
            range(
                page_start,
                page_end + 1,
            )
        )

    page_number = chunk.get("page_number")

    if isinstance(page_number, int):
        return [page_number]

    return []


def normalize_citations(answer: str, chunks: list[dict]) -> str:
    """
    Normalize citation groups in an answer string into individual bracketed references.

    Groups such as "[S1; S2, p. 3]" are split into "[S1][S2]". Citation IDs are
    validated against the available chunks, duplicate IDs within a group are
    removed, and any group containing an unknown or malformed ID is left as-is.
    """

    answer = re.sub(
        r"\[\s*Reference\s+ID\s*:\s*(S\d+)\s*\]",
        lambda match: f"[{match.group(1).upper()}]",
        answer,
        flags=re.IGNORECASE,
    )

    answer = re.sub(
        r"\(\s*Reference\s+ID\s*:\s*(S\d+)\s*\)",
        lambda match: f"[{match.group(1).upper()}]",
        answer,
        flags=re.IGNORECASE,
    )

    valid_ids = {f"S{i}" for i in range(1, len(chunks) + 1)}

    def replace_group(match: re.Match) -> str:
        parts = match.group(1).split(";")
        source_ids = []

        for part in parts:
            citation = re.fullmatch(r"(S[1-9]\d*)(?:,\s*.+)?", part.strip())
            if citation is None or citation.group(1) not in valid_ids:
                return match.group(0)

            source_ids.append(citation.group(1))

        return "".join(f"[{source_id}]" for source_id in dict.fromkeys(source_ids))

    def move_parenthetical_citation(match: re.Match) -> str:
        label, source_id = match.groups()
        source_id = source_id.upper()

        if source_id not in valid_ids:
            return match.group(0)

        return f"({label.rstrip()}) [{source_id}]"

    answer = re.sub(
        r"\(([^()\n]+),\s*(S[1-9]\d*)\s*\)",
        move_parenthetical_citation,
        answer,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\[(S[1-9]\d*[^\[\]\n]*)\]", replace_group, answer)


def format_sources(
    chunks: List[dict],
    answer: str,
) -> List[dict]:
    """
    Group retrieved chunks by filename and combine
    their page numbers.

    The output format remains compatible with the
    current frontend.
    """

    cited_numbers = dict.fromkeys(re.findall(r"\[S([1-9]\d*)\]", answer))
    sources = []

    for number in sorted(cited_numbers, key=int):
        index = int(number) - 1
        if index >= len(chunks):
            continue

        chunk = chunks[index]
        sources.append(
            {
                "source_id": f"S{number}",
                "file_name": chunk.get("file_name", "unknown"),
                "pages": get_page_numbers(chunk),
            }
        )

    return sources


def renumber_citations(
    answer: str,
    sources: list[dict],
) -> tuple[str, list[dict]]:
    citation_pattern = r"\[(S[1-9]\d*)\]"
    sources_by_id = {source["source_id"]: source for source in sources}

    cited_ids = dict.fromkeys(re.findall(citation_pattern, answer))
    ordered_ids = [source_id for source_id in cited_ids if source_id in sources_by_id]
    new_ids = {
        source_id: str(number) for number, source_id in enumerate(ordered_ids, start=1)
    }

    def replace_citation(match: re.Match) -> str:
        new_id = new_ids.get(match.group(1))
        return f"[{new_id}]" if new_id else match.group(0)

    numbered_answer = re.sub(citation_pattern, replace_citation, answer)
    numbered_sources = [
        {**sources_by_id[source_id], "source_id": new_ids[source_id]}
        for source_id in ordered_ids
    ]

    return numbered_answer, numbered_sources


def format_chunk_for_prompt(
    chunk: dict,
    source_number: int,
) -> str:
    """
    Format one retrieved chunk before adding it
    to the OpenAI prompt.

    This allows the model to see the complete
    legal hierarchy of the chunk.
    """

    metadata_lines = [
        f"Reference ID: S{source_number}",
        ("Source document: " f"{chunk.get('file_name', 'unknown')}"),
        ("Document type: " f"{chunk.get('document_type', 'unknown')}"),
    ]

    page_start = chunk.get(
        "page_start",
        chunk.get(
            "page_number",
            "unknown",
        ),
    )

    page_end = chunk.get(
        "page_end",
        page_start,
    )

    if page_start != "unknown" and page_end != "unknown":
        if page_start == page_end:
            metadata_lines.append(f"Page: {page_start}")
        else:
            metadata_lines.append(f"Pages: {page_start}-{page_end}")

    title_number = chunk.get("title_number")
    chapter_number = chunk.get("chapter_number")
    section_number = chunk.get("section_number")
    article_number = chunk.get("article_number")
    protocol_number = chunk.get("protocol_number")

    if title_number:
        metadata_lines.append(f"Title: {title_number}")

    if chapter_number:
        metadata_lines.append(f"Chapter: {chapter_number}")

    if section_number:
        metadata_lines.append(f"Section: {section_number}")

    if protocol_number:
        metadata_lines.append(f"Protocol: {protocol_number}")

    if article_number:
        metadata_lines.append(f"Article: {article_number}")

    metadata_text = "\n".join(metadata_lines)

    chunk_text = chunk.get(
        "text",
        "",
    ).strip()

    return f"[Retrieved legal source]\n" f"{metadata_text}\n\n" f"{chunk_text}"


def build_context_text(
    retrieved_chunks: List[dict],
) -> str:
    """
    Combine all retrieved chunks into one context
    string for the answer-generation prompt.
    """

    formatted_chunks = []

    for source_number, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):
        formatted_chunk = format_chunk_for_prompt(
            chunk=chunk,
            source_number=source_number,
        )

        formatted_chunks.append(formatted_chunk)

    return "\n\n---\n\n".join(formatted_chunks)


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    original_name = os.path.basename(file.filename)

    document_id = f"upload_{uuid.uuid4().hex}"

    os.makedirs(DATA_PATH, exist_ok=True)

    dest_path = os.path.join(DATA_PATH, f"{document_id}.pdf")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", dir=DATA_PATH) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        shutil.move(tmp_path, dest_path)
        collection = get_collection()
        count = ingest_pdf(
            dest_path,
            collection,
            is_upload=True,
            document_id=document_id,
            display_name=original_name,
        )
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    if count == 0:
        raise HTTPException(
            status_code=422,
            detail="No extractable text was found in the uploaded PDF.",
        )

    return {
        "document_id": document_id,
        "file_name": original_name,
        "chunks_indexed": count,
    }


@router.post("/ask")
def ask_question(
    request: QuestionRequest,
):
    """
    Receive a question, retrieve legal context,
    generate an answer, and return its sources.
    """

    question = request.question.strip()

    if is_small_talk(question):
        return {
            "question": question,
            "context": "",
            "answer": ("Hi, I’m AcquisAI. " "How can I help today?"),
            "sources": [],
        }

    retrieved_chunks = retrieve_context(
        question=question,
        n_results=RETRIEVAL_TOP_K,
        document_id=request.document_id,
    )

    if (
        retrieved_chunks
        and isinstance(retrieved_chunks, list)
        and retrieved_chunks[0].get("needs_clarification")
    ):
        clarification = retrieved_chunks[0]
        return {
            "question": question,
            "context": "",
            "answer": (
                "That article appears in more than one document or protocol. "
                "Which one did you mean?"
            ),
            "sources": [],
            "needs_clarification": True,
            "clarification_reason": clarification.get("reason"),
            "options": clarification.get("options", []),
        }

    if not retrieved_chunks:
        return {
            "question": question,
            "context": "",
            "answer": (
                "I could not find the requested " "provision in the provided documents."
            ),
            "sources": [],
        }

    unique_chunks = {}

    for chunk in retrieved_chunks:
        text = " ".join(chunk["text"].split())
        key = (
            chunk.get("document_id") or chunk.get("file_name"),
            tuple(get_page_numbers(chunk)),
            text,
        )
        unique_chunks.setdefault(key, chunk)

    retrieved_chunks = list(unique_chunks.values())

    context_text = build_context_text(retrieved_chunks)

    prompt = build_rag_prompt(
        context=context_text,
        question=question,
    )
    draft = generate_answer(prompt)

    review_prompt = build_review_prompt(
        context=context_text,
        question=question,
        draft=draft,
    )

    answer = generate_answer(review_prompt)
    answer = normalize_citations(answer, retrieved_chunks)
    sources = format_sources(retrieved_chunks, answer)
    answer, sources = renumber_citations(answer, sources)

    return {
        "question": question,
        "context": context_text,
        "answer": answer,
        "sources": sources,
    }


@router.get("/documents")
def list_documents():
    """Returns ONLY uploaded documents (excludes built-in treaties)."""
    collection = get_collection()
    records = collection.get(where={"is_upload": True}, include=["metadatas"])

    docs = {}
    for meta in records["metadatas"]:
        doc_id = meta.get("document_id")
        if doc_id and doc_id not in docs:
            docs[doc_id] = meta.get("file_name")

    return [{"document_id": k, "file_name": v} for k, v in docs.items()]
