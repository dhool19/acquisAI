import os
from dotenv import load_dotenv

load_dotenv()

DATA_PATH = "data"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "eu_legal_documents_v2"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OPENAI_MODEL_NAME = "gpt-4.1-mini"

RETRIEVAL_TOP_K = 5
CHUNK_SIZE = 3500

PROTOCOL_FILE = "EU Treaty – Protocols (Detailed Rules).pdf"
MAIN_TREATY_FILE = "EU Treaty – Main Text (Lisbon Treaty).pdf"
