import os
import re
import chromadb
import pdfplumber
from sentence_transformers import SentenceTransformer

from app.core.config import (
    DATA_PATH,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    UPLOAD_COLLECTION_NAME,
)

model = SentenceTransformer(EMBEDDING_MODEL_NAME)

ARTICLE_HEADING = re.compile(
    r"^[ \t]*Article[ \t]+(\d+[a-z]?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

PROTOCOL_HEADING = re.compile(
    r"(?im)^[ \t]*PROTOCOL\s*\(\s*No\.?\s*(\d+)\s*\)",
)

OFFICIAL_JOURNAL_LINE = re.compile(
    r"^[^\n]*Official Journal of the European Union[^\n]*$",
    re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Clean EU legal text: strip lines, drop blanks, remove boilerplate."""
    clean_lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if "OJ L" in line or "Special edition" in line:
            continue
        clean_lines.append(line)
    return "\n\n".join(clean_lines)


def load_pdf_pages(path: str):
    """Extract text from each page of a PDF, skipping blank pages."""
    pages = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                pages.append(
                    {
                        "page_number": page_number,
                        "text": page_text.strip(),
                    }
                )
    return pages


def get_pdf_files(data_dir: str):
    """Return full paths of all .pdf files in data_dir, non-recursively."""
    return [
        os.path.join(data_dir, file)
        for file in os.listdir(data_dir)
        if file.lower().endswith(".pdf") and not file.startswith("upload_")
    ]


def build_full_text_and_page_map(pages):
    """Concatenate cleaned page texts and record each page's char offsets."""
    full_text = ""
    page_map = []
    for page in pages:
        cleaned = clean_text(page["text"])
        if not cleaned:
            continue
        start_idx = len(full_text)
        full_text += cleaned + "\n\n"
        end_idx = len(full_text)
        page_map.append(
            {
                "page_number": page["page_number"],
                "start": start_idx,
                "end": end_idx,
            }
        )
    return full_text, page_map


def _pages_for_span(start, end, full_text, page_map):
    """Return the list of page numbers covered by full_text[start:end]."""
    return [
        page["page_number"]
        for page in page_map
        if page["start"] < end
        and start < page["end"]
        and OFFICIAL_JOURNAL_LINE.sub(
            "",
            full_text[max(start, page["start"]) : min(end, page["end"])],
        ).strip()
    ]


def article_passages(full_text, page_map, end_offset=None):
    """Split on bare "Article N" heading lines."""
    if end_offset is None:
        end_offset = len(full_text)

    headings = list(ARTICLE_HEADING.finditer(full_text, 0, end_offset))
    for index, heading in enumerate(headings):
        start = heading.start()
        end = headings[index + 1].start() if index + 1 < len(headings) else end_offset
        article_text = full_text[start:end]
        article_pages = _pages_for_span(start, end, full_text, page_map)
        if not article_pages:
            continue
        yield OFFICIAL_JOURNAL_LINE.sub("", article_text).strip(), {
            "article_number": heading.group(1).lower(),
            "page_start": article_pages[0],
            "page_end": article_pages[-1],
        }


def protocol_passages(full_text, page_map):
    """Split into protocols, then into articles within each protocol."""
    protocol_headings = list(PROTOCOL_HEADING.finditer(full_text))

    for p_index, p_heading in enumerate(protocol_headings):
        protocol_number = int(p_heading.group(1))
        p_start = p_heading.start()
        p_end = (
            protocol_headings[p_index + 1].start()
            if p_index + 1 < len(protocol_headings)
            else len(full_text)
        )
        protocol_text = full_text[p_start:p_end]

        article_headings = list(ARTICLE_HEADING.finditer(protocol_text))
        if not article_headings:
            pages = _pages_for_span(p_start, p_end, full_text, page_map)
            if pages:
                yield OFFICIAL_JOURNAL_LINE.sub("", protocol_text).strip(), {
                    "protocol_number": protocol_number,
                    "page_start": pages[0],
                    "page_end": pages[-1],
                }
            continue

        for a_index, a_heading in enumerate(article_headings):
            a_start_rel = a_heading.start()
            a_end_rel = (
                article_headings[a_index + 1].start()
                if a_index + 1 < len(article_headings)
                else len(protocol_text)
            )
            a_start = p_start + a_start_rel
            a_end = p_start + a_end_rel
            article_text = full_text[a_start:a_end]
            pages = _pages_for_span(a_start, a_end, full_text, page_map)
            if not pages:
                continue
            yield OFFICIAL_JOURNAL_LINE.sub("", article_text).strip(), {
                "article_number": a_heading.group(1).lower(),
                "protocol_number": protocol_number,
                "page_start": pages[0],
                "page_end": pages[-1],
            }


def page_passages(pages):
    """Fallback splitter: one passage per page."""
    for page in pages:
        cleaned = clean_text(page["text"])
        if not cleaned:
            continue
        yield cleaned, {
            "page_start": page["page_number"],
            "page_end": page["page_number"],
        }


def choose_passages(full_text, page_map, pages):
    """Pick a splitter based on document content, not on filename."""
    first_protocol = PROTOCOL_HEADING.search(full_text)

    if first_protocol:
        treaty_end = first_protocol.start()

        if ARTICLE_HEADING.search(full_text, 0, treaty_end):
            for text, metadata in article_passages(
                full_text, page_map, end_offset=treaty_end
            ):
                yield text, {**metadata, "document_part": "Main Text"}

        for text, metadata in protocol_passages(full_text, page_map):
            yield text, {**metadata, "document_part": "Protocol/Statute"}

    elif ARTICLE_HEADING.search(full_text):

        for text, metadata in article_passages(full_text, page_map):
            yield text, {**metadata, "document_part": "Main Text"}

    else:
        yield from page_passages(pages)


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def get_upload_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(name=UPLOAD_COLLECTION_NAME)


def ingest_pdf(
    pdf_path, collection, is_upload=False, document_id=None, display_name=None
):
    pages = load_pdf_pages(pdf_path)
    if not pages:
        return 0

    file_name = display_name or os.path.basename(pdf_path)
    if document_id is None:
        document_id = os.path.splitext(os.path.basename(pdf_path))[0]

    existing = collection.get(where={"document_id": document_id}, include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    full_text, page_map = build_full_text_and_page_map(pages)
    if not full_text.strip():
        return 0

    passages = choose_passages(full_text, page_map, pages)

    written = 0
    for chunk_index, (chunk, extra_metadata) in enumerate(passages):
        if not chunk:
            continue

        embedding = model.encode(chunk).tolist()

        metadata = {
            "document_id": document_id,
            "file_name": file_name,
            "source": pdf_path,
            "chunk_index": chunk_index,
            "document_part": "Other",
            "is_upload": is_upload,
        }
        metadata.update(extra_metadata)

        if "article_number" in metadata and "protocol_number" in metadata:
            provision_id = (
                f"{document_id}:Protocol{metadata['protocol_number']}:"
                f"Article{metadata['article_number']}"
            )
        elif "article_number" in metadata:
            provision_id = f"{document_id}:Article{metadata['article_number']}"
        elif "protocol_number" in metadata:
            provision_id = f"{document_id}:Protocol{metadata['protocol_number']}"
        else:
            provision_id = f"{document_id}:page{metadata['page_start']}"
        metadata["provision_id"] = provision_id

        chunk_id = f"{document_id}_chunk_{chunk_index}"
        collection.upsert(
            ids=[chunk_id],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[metadata],
        )
        written += 1

    print(f"Ingested {written} chunks from {file_name} ({document_id})")
    return written


def ingest(rebuild: bool = False):
    """Ingest all PDFs in DATA_PATH into the vector collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    if rebuild:
        try:
            client.delete_collection(name=COLLECTION_NAME)
            print(f"Deleted existing collection: {COLLECTION_NAME}")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"{DATA_PATH} folder not found")

    pdf_files = get_pdf_files(DATA_PATH)
    if not pdf_files:
        raise FileNotFoundError("No PDF files found in data folder")

    total_chunks = 0
    for pdf_path in pdf_files:
        print(f"Reading {pdf_path}...")
        total_chunks += ingest_pdf(pdf_path, collection, is_upload=False)

    print(f"Total ingested chunks: {total_chunks}")
    return total_chunks


if __name__ == "__main__":
    ingest(rebuild=True)
