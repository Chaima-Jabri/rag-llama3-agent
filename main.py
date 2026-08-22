import logging

from langchain_community.llms import Ollama
import gradio as gr

from app.config import PDF_PATH, LLM_MODEL
from app.logging_setup import setup_logging
from app.loader import load_documents
from app.vectorstore import build_vectorstore, retrieve_chunks
from app.chain import create_qa_chain
from app.agent import create_agent

setup_logging()
logger = logging.getLogger(__name__)

llm = Ollama(model=LLM_MODEL)

documents = load_documents(PDF_PATH)
vectorstore = build_vectorstore(documents)

qa_chain = create_qa_chain(llm, vectorstore)
agent = create_agent(llm, qa_chain)

def agent_answer(question):
    if not question or not question.strip():
        return "Ask something first."

    # bail out before hitting the LLM if there's nothing to ground the answer on
    chunks = retrieve_chunks(vectorstore, question)
    if not chunks:
        logger.warning("skipping agent call, no retrieval for: %r", question)
        return "Couldn't find anything relevant to that in the document."

    return agent.run(question)

iface = gr.Interface(
    fn=agent_answer,
    inputs=gr.Textbox(lines=2, placeholder="Ask a question about your PDF..."),
    outputs="text",
    title="LLama3 Agent PDF QA"
)

iface.launch()
