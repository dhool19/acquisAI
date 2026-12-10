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
    CHUNK_SIZE,
    PROTOCOL_FILE,
    MAIN_TREATY_FILE,
)

model = SentenceTransformer(EMBEDDING_MODEL_NAME)
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

try:
    client.delete_collection(name=COLLECTION_NAME)
    print(f"Deleted existing collection: {COLLECTION_NAME}")
except Exception:
    pass

collection = client.create_collection(name=COLLECTION_NAME)
PROTOCOL_HEADING = re.compile(r"(?im)^[ \t]*PROTOCOL\s*\(\s*No\.?\s*(\d+)\s*\)")

ARTICLE_HEADING = re.compile(
    r"^[ \t]*Article[ \t]+(\d+[a-z]?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
OFFICIAL_JOURNAL_LINE = re.compile(
    r"^[^\n]*Official Journal of the European Union[^\n]*$",
    re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Clean EU legal text: strip lines, drop blanks, remove "OJ L" and
    "Special edition" boilerplate lines, and join the rest as paragraphs
    separated by blank lines."""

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
    """Extract text from each page of a PDF, skipping blank/empty pages.

    Returns a list of {"page_number": int, "text": str} dicts, with
    1-based page numbers and stripped page text.
    """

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


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE):
    """Split legal text into chunks of ~chunk_size chars, breaking on
    "Article N" boundaries so articles stay intact where possible.
    Returns a list of chunk strings."""

    article_splits = re.split(r"(?=\nArticle \d+|\nArticle \d+\(|^Article \d+)", text)
    chunks = []
    current_chunk = ""
    for section in article_splits:
        section = section.strip()
        if not section:
            continue
        if len(current_chunk) + len(section) <= chunk_size:
            current_chunk += "\n\n" + section
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = section
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


def get_pdf_files(data_dir: str):
    """Return full paths of all .pdf files in data_dir,
    non-recursively."""

    return [
        os.path.join(data_dir, file)
        for file in os.listdir(data_dir)
        if file.lower().endswith(".pdf")
    ]


def article_passages(full_text, page_map):
    headings = list(ARTICLE_HEADING.finditer(full_text))

    for index, heading in enumerate(headings):
        start = heading.start()
        end = (
            headings[index + 1].start() if index + 1 < len(headings) else len(full_text)
        )

        article_text = full_text[start:end]
        article_pages = [
            page["page_number"]
            for page in page_map
            if page["start"] < end
            and start < page["end"]
            and OFFICIAL_JOURNAL_LINE.sub(
                "",
                full_text[max(start, page["start"]) : min(end, page["end"])],
            ).strip()
        ]

        if article_pages:
            yield OFFICIAL_JOURNAL_LINE.sub("", article_text).strip(), {
                "article_number": heading.group(1).lower(),
                "page_number": article_pages[0],
                "page_start": article_pages[0],
                "page_end": article_pages[-1],
            }


def ingest():
    """Ingest all PDFs in DATA_PATH into the vector collection.

    For each PDF: extract pages, clean text, concatenate with a page-offset
    map, chunk on article boundaries, embed each chunk, and upsert into
    `collection` with metadata (source, file_name, page_number,
    chunk_index, provision_id).
    """

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"{DATA_PATH} folder not found")

    pdf_files = get_pdf_files(DATA_PATH)
    if not pdf_files:
        raise FileNotFoundError("No PDF files found in data folder")

    total_chunks = 0

    for pdf_path in pdf_files:
        print(f"Reading {pdf_path}...")
        pages = load_pdf_pages(pdf_path)
        if not pages:
            continue

        file_name = os.path.basename(pdf_path)

        if "Main Text" in file_name:
            prefix = "TEU"
        elif "Protocols" in file_name:
            prefix = "Protocol"
        elif "Declarations" in file_name:
            prefix = "Declaration"
        else:
            prefix = "Annex"

        current_protocol_number = None

        file_chunk_count = 0
        full_text = ""
        page_map = []

        for page in pages:
            cleaned = clean_text(page["text"])
            if cleaned:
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

        if file_name == PROTOCOL_FILE:
            full_text_parts = re.split(
                r"(?im)(?=^[ \t]*PROTOCOL\s*\(\s*No\.?\s*\d+\s*\))",
                full_text,
            )
            chunks = []
            for part in full_text_parts:
                if part.strip():
                    chunks.extend(chunk_text(part, chunk_size=CHUNK_SIZE))
        else:
            chunks = chunk_text(full_text, chunk_size=CHUNK_SIZE)

        if file_name == MAIN_TREATY_FILE:
            passages = list(article_passages(full_text, page_map))
        else:
            passages = [(chunk, {}) for chunk in chunks]

        for chunk_index, (chunk, article_metadata) in enumerate(passages):
            embedding = model.encode(chunk).tolist()
            chunk_start = full_text.find(chunk)
            page_number = "unknown"
            for pm in page_map:
                if pm["start"] <= chunk_start < pm["end"]:
                    page_number = pm["page_number"]
                    break

            article_matches = re.findall(r"Article\s+(\d+)", chunk)
            if article_matches:
                primary_article = article_matches[0]
                provision_id = f"{prefix}:{primary_article}"
            else:
                provision_id = f"{prefix}:General"

            metadata = {
                "source": pdf_path,
                "file_name": file_name,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "provision_id": provision_id,
            }

            if article_metadata:
                metadata.update(article_metadata)
                metadata["provision_id"] = (
                    f"{prefix}:{article_metadata['article_number']}"
                )

            if file_name == PROTOCOL_FILE:
                heading = PROTOCOL_HEADING.search(chunk)
                if heading:
                    current_protocol_number = int(heading.group(1))
                if current_protocol_number is not None:
                    metadata["protocol_number"] = current_protocol_number

            chunk_id = f"{file_name}_chunk_{chunk_index}"
            collection.upsert(
                ids=[chunk_id],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[metadata],
            )
            file_chunk_count += 1

        total_chunks += file_chunk_count
        print(f"Ingested {file_chunk_count} chunks from {file_name}")

    print(f"Total ingested chunks: {total_chunks}")


if __name__ == "__main__":
    ingest()
