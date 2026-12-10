import os
from dotenv import load_dotenv

load_dotenv()

# Paths
DATA_PATH = "data"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "eu_legal_documents_v2"

# Uploaded documents
UPLOAD_PATH = "uploads"
UPLOAD_COLLECTION_NAME = "eu_legal_uploads"

# Models
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OPENAI_MODEL_NAME = "gpt-4.1-mini"

# Retrieval
RETRIEVAL_TOP_K = 5
CHUNK_SIZE = 3500

# Built-in document filenames
PROTOCOL_FILE = "EU Treaty – Protocols (Detailed Rules).pdf"
MAIN_TREATY_FILE = "EU Treaty – Main Text (Lisbon Treaty).pdf"

# Document scoping (retriever)
TEU_DOCUMENT_ID = os.getenv("TEU_DOCUMENT_ID")
TFEU_DOCUMENT_ID = os.getenv("TFEU_DOCUMENT_ID")
EQUIVALENCE_TABLE_FILE = os.getenv(
    "EQUIVALENCE_TABLE_FILE",
    "EU Treaty – Annexes (Lists & Technical Data).pdf",
)

# Shared metadata vocabulary
DOCUMENT_PART_MAIN = "Main Text"
DOCUMENT_PART_PROTOCOL = "Protocol/Statute"
PASSAGE_TYPE_EQUIVALENCE = "equivalence_table"
