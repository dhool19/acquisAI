from typing import Dict, List, Set

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.core.prompts import build_rag_prompt
from app.services.openai_service import generate_answer
from app.services.retriever import retrieve_context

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


def format_sources(
    chunks: List[dict],
) -> List[dict]:
    """
    Group retrieved chunks by filename and combine
    their page numbers.

    The output format remains compatible with the
    current frontend.
    """

    grouped_sources: Dict[str, Set[int]] = {}

    for chunk in chunks:
        file_name = chunk.get(
            "file_name",
            "unknown",
        )

        if file_name not in grouped_sources:
            grouped_sources[file_name] = set()

        pages = get_page_numbers(chunk)

        grouped_sources[file_name].update(pages)

    formatted_sources = []

    for file_name, pages in grouped_sources.items():
        formatted_sources.append(
            {
                "file_name": file_name,
                "pages": sorted(pages),
            }
        )

    return formatted_sources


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

    if title_number:
        metadata_lines.append(f"Title: {title_number}")

    if chapter_number:
        metadata_lines.append(f"Chapter: {chapter_number}")

    if section_number:
        metadata_lines.append(f"Section: {section_number}")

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
        n_results=5,
    )

    if not retrieved_chunks:
        return {
            "question": question,
            "context": "",
            "answer": (
                "I could not find the requested " "provision in the provided documents."
            ),
            "sources": [],
        }

    context_text = build_context_text(retrieved_chunks)

    prompt = build_rag_prompt(
        context=context_text,
        question=question,
    )

    answer = generate_answer(prompt)

    sources = format_sources(retrieved_chunks)

    return {
        "question": question,
        "context": context_text,
        "answer": answer,
        "sources": sources,
    }
