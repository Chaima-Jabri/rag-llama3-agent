import os

# was hardcoded in loader.py/vectorstore.py/main.py before, pulled out so
# eval.py and main.py stay in sync
PDF_PATH = os.path.join("data", "2507.23751v1-1.pdf")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3"

TOP_K = 4

# word-overlap ratio below this = flag as low confidence in eval.py
RELEVANCE_THRESHOLD = 0.2
