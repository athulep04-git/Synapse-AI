
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

INVOICE_DIR = DATA_DIR / "invoices"
FEEDBACK_DIR = DATA_DIR / "feedback"
RAG_DIR = DATA_DIR / "rag_documents"
IMAGE_DIR = DATA_DIR / "product_images"
EVALUATION_DIR = DATA_DIR / "evaluation"

# Execution settings
DEVICE = "cpu"

# OCR
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
OCR_ENGINES = ["Tesseract", "EasyOCR"]

# RAG
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5

# Upload limits
MAX_UPLOAD_SIZE_MB = 20

# Create required directories
for directory in [
    DATA_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    INVOICE_DIR,
    FEEDBACK_DIR,
    RAG_DIR,
    IMAGE_DIR,
    EVALUATION_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
