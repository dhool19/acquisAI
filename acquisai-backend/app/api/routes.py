import os
import uuid
import shutil
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.prompts import build_rag_prompt, build_review_prompt
from app.core.config import RETRIEVAL_TOP_K, UPLOAD_PATH
from app.services.openai_service import generate_answer
from app.services.retriever import retrieve_context
from ingest import ingest_pdf, get_collection, get_upload_collection
from app.api.schemas import QuestionRequest
from app.services.answer_service import (
    is_small_talk,
    get_page_numbers,
    normalize_citations,
    format_sources,
    renumber_citations,
    build_context_text,
)

router = APIRouter()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Index an uploaded PDF under a generated ID and
    return its display name and chunk count.
    """

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    original_name = os.path.basename(file.filename)
    document_id = f"upload_{uuid.uuid4().hex}"

    os.makedirs(UPLOAD_PATH, exist_ok=True)
    dest_path = os.path.join(UPLOAD_PATH, f"{document_id}.pdf")

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".pdf", dir=UPLOAD_PATH
    ) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        shutil.move(tmp_path, dest_path)
        collection = get_upload_collection()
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

    is_upload = bool(request.document_id and request.document_id.startswith("upload_"))
    active_collection = get_upload_collection() if is_upload else get_collection()

    retrieved_chunks = retrieve_context(
        question=question,
        n_results=RETRIEVAL_TOP_K,
        document_id=request.document_id,
        collection=active_collection,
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
    """
    Returns ONLY uploaded documents
    excludes built-in treaties.
    """

    collection = get_upload_collection()
    records = collection.get(where={"is_upload": True}, include=["metadatas"])

    docs = {}
    for meta in records["metadatas"]:
        doc_id = meta.get("document_id")
        if doc_id and doc_id not in docs:
            docs[doc_id] = meta.get("file_name")

    return [{"document_id": k, "file_name": v} for k, v in docs.items()]
