from langchain_community.llms import Ollama
import gradio as gr
from app.loader import load_documents
from app.vectorstore import build_vectorstore
from app.chain import create_qa_chain
from app.agent import create_agent

llm = Ollama(model="llama3")

pdf_path = "data/2507.23751v1-1.pdf"
documents = load_documents(pdf_path)
vectorstore = build_vectorstore(documents)

qa_chain = create_qa_chain(llm, vectorstore)
agent = create_agent(llm, qa_chain)

def agent_answer(question):
    return agent.run(question)

iface = gr.Interface(
    fn=agent_answer,
    inputs=gr.Textbox(lines=2, placeholder="Ask a question about your PDF..."),
    outputs="text",
    title="LLama3 Agent PDF QA"
)

iface.launch()
