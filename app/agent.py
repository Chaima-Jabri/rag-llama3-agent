from langchain.agents import initialize_agent, Tool
from langchain.agents.agent_types import AgentType

def create_agent(llm, qa_chain):
    tools = [
        Tool(
            name="PDF QA Tool",
            func=qa_chain.run,
            description="Useful for answering questions about the PDF content."
        )
    ]
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )
