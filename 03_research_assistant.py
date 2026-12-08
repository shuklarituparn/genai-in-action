# python 03_research_assistant.py ["question"]
# Agent with two tools: arXiv search and search over the local report.
import json
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from llm import MODEL, client
from rag import Index

index = Index("data/sample_report.txt")


def search_arxiv(query, max_results=3):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"all:{query}", "max_results": max_results}
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            root = ET.fromstring(r.read())
    except Exception as e:
        # hand the error to the model instead of crashing, it can try the other tool
        return f"ERROR: arXiv is unreachable ({e}). Try another tool."
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("a:entry", ns):
        papers.append({
            "title": " ".join(entry.findtext("a:title", "", ns).split()),
            "published": entry.findtext("a:published", "", ns)[:10],
            "abstract": " ".join(entry.findtext("a:summary", "", ns).split())[:600],
            "url": entry.findtext("a:id", "", ns),
        })
    return json.dumps(papers, indent=1) if papers else "No papers found."


def search_documents(query):
    return "\n\n".join(f"[chunk {i}] {text}" for i, _, text in index.search(query))


TOOLS = {"search_arxiv": search_arxiv, "search_documents": search_documents}

# this is the only thing the model knows about the tools
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_arxiv",
        "description": "Search published scientific papers on arXiv. Use for external evidence.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Short keyword query in English"},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "search_documents",
        "description": "Search the university's internal AI tutor pilot report. Use for our own data.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for"},
        }, "required": ["query"]},
    }},
]

SYSTEM = (
    "You are a research assistant. Use the tools to collect evidence before answering. "
    "Compare our internal results with published research when both are relevant. "
    "In the final answer, say which statements come from the internal report and which "
    "from arXiv papers (give paper titles). If the evidence is weak, say so."
)


def run_agent(question, max_steps=6):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SPECS, temperature=0.2
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content  # no tool requested, so this is the final answer
        messages.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            print(f"  step {step}: {call.function.name}({args})")
            fn = TOOLS.get(call.function.name)
            try:
                result = fn(**args) if fn else f"ERROR: unknown tool {call.function.name}"
            except Exception as e:
                result = f"ERROR: {e}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return "Stopped: step limit reached without a final answer."


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or (
        "Our pilot of an LLM tutor improved pass rates. Is that consistent with "
        "published research on LLM tutoring? What should we check before scaling up?"
    )
    print("Question:", question, "\n")
    print("\n" + run_agent(question))
