import json
import logging
import re
from pathlib import Path

from langchain_community.llms import Ollama

from app.config import PDF_PATH, LLM_MODEL, TOP_K, RELEVANCE_THRESHOLD
from app.logging_setup import setup_logging
from app.loader import load_documents
from app.vectorstore import build_vectorstore, retrieve_chunks
from app.chain import create_qa_chain

setup_logging()
logger = logging.getLogger(__name__)

# mix of questions actually covered by the PDF and a couple that aren't,
# so the eval isn't just testing the easy path
TEST_QUESTIONS = [
    "What is CoT-Self-Instruct?",
    "What benchmarks is the method evaluated on?",
    "Who wrote this paper?",
    "How does this compare to s1k and OpenMathReasoning?",
    "What is the capital of France?",
    "What database should I use to deploy this in production?",
]

STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "and", "or",
    "what", "does", "how", "this", "paper", "with", "was", "were", "it", "i",
}


def word_overlap(question, text):
    # crude but fast: how many non-stopword question terms show up in the chunk
    q_words = set(re.findall(r"[a-z0-9]+", question.lower())) - STOPWORDS
    if not q_words:
        return 0.0
    c_words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return len(q_words & c_words) / len(q_words)


def score_chunks(question, chunks):
    if not chunks:
        return 0.0
    return sum(word_overlap(question, c.page_content) for c in chunks) / len(chunks)


def run_eval(out_path="eval_results.json"):
    documents = load_documents(PDF_PATH)
    vectorstore = build_vectorstore(documents)
    llm = Ollama(model=LLM_MODEL)
    qa_chain = create_qa_chain(llm, vectorstore)

    results = []
    low_confidence_count = 0

    for question in TEST_QUESTIONS:
        chunks = retrieve_chunks(vectorstore, question, k=TOP_K)
        relevance = score_chunks(question, chunks)
        low_confidence = relevance < RELEVANCE_THRESHOLD

        if not chunks:
            answer = None
        else:
            answer = qa_chain.run(question)

        if low_confidence and answer is not None:
            low_confidence_count += 1
            logger.warning("low confidence retrieval (score=%.2f): %s", relevance, question)

        results.append({
            "question": question,
            "answer": answer,
            "relevance_score": round(relevance, 3),
            "chunks_retrieved": len(chunks),
            "low_confidence": low_confidence,
            "chunk_preview": [c.page_content[:120] for c in chunks],
        })

    summary = {
        "model": LLM_MODEL,
        "pdf": PDF_PATH,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "total_questions": len(TEST_QUESTIONS),
        "low_confidence_count": low_confidence_count,
        "results": results,
    }

    Path(out_path).write_text(json.dumps(summary, indent=2))
    logger.info("wrote %s (%d/%d low confidence)", out_path, low_confidence_count, len(TEST_QUESTIONS))
    return summary


if __name__ == "__main__":
    run_eval()
