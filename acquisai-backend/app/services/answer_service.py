import re
from typing import List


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
        "good night",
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
    Group retrieved chunks by filename and combine their page numbers.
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
    """
    Renumber citations in first-use order as [1], [2], ... and return the
    answer with a matching renumbered source list; unknown IDs are left as-is.
    """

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
    Format one retrieved chunk before adding it to the OpenAI prompt.
    This allows the model to see the complete legal hierarchy of the chunk.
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
    Combine all retrieved chunks into one context string for the answer-generation prompt.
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
