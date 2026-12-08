# python 07_langchain_agent.py ["question"]
# Demo 3 again, this time LangChain runs the loop.
import importlib
import sys

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from llm import API_KEY, BASE_URL, MODEL

# module name starts with a digit, so a normal import does not work
demo3 = importlib.import_module("03_research_assistant")


# langchain builds the tool description from the signature and the docstring
def search_arxiv(query: str) -> str:
    """Search published scientific papers on arXiv. Use for external evidence."""
    return demo3.search_arxiv(query)


def search_documents(query: str) -> str:
    """Search the university's internal AI tutor pilot report. Use for our own data."""
    return demo3.search_documents(query)


agent = create_agent(
    model=ChatOpenAI(model=MODEL, base_url=BASE_URL, api_key=API_KEY, temperature=0.2),
    tools=[search_arxiv, search_documents],
    system_prompt=demo3.SYSTEM,
)

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or (
        "Our pilot of an LLM tutor improved pass rates. Is that consistent with "
        "published research on LLM tutoring? What should we check before scaling up?"
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"recursion_limit": 12},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  tool call: {call['name']}({call['args']})")
    print("\n" + result["messages"][-1].content)
