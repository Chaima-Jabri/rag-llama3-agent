import logging

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

from app.config import EMBEDDING_MODEL, TOP_K

logger = logging.getLogger(__name__)


def build_vectorstore(documents):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.from_documents(documents, embeddings)


def retrieve_chunks(vectorstore, query, k=TOP_K):
    # centralize the empty-result case so callers don't all have to check for it
    docs = vectorstore.similarity_search(query, k=k)
    if not docs:
        logger.warning("no chunks retrieved for query: %r", query)
    return docs
