# python 04_report_generator.py [file] ["topic"]
# outline -> sections -> review -> report.md
import json
import sys

from llm import chat
from rag import Index, format_sources

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_report.txt"
topic = sys.argv[2] if len(sys.argv) > 2 else (
    "Briefing for the dean: should we extend the AI tutor pilot to all first-year courses?"
)
index = Index(path)

print("1/4 planning ...")
outline = json.loads(chat(
    [
        {"role": "system", "content": (
            "You plan short reports. Reply with JSON only: "
            '{"title": string, "sections": [{"heading": string, "question": string}]}. '
            "Use 3 or 4 sections. Each question must be answerable from a source document "
            "and is used to search it."
        )},
        {"role": "user", "content": f"Report topic: {topic}"},
    ],
    temperature=0,
    response_format={"type": "json_object"},
))

# one call per section, each sees only the chunks retrieved for its question
sections = []
for n, sec in enumerate(outline["sections"], 1):
    print(f"2/4 writing section {n}: {sec['heading']}")
    hits = index.search(sec["question"], k=3)
    body = chat([
        {"role": "system", "content": (
            "Write one section of a report, 80 to 120 words, for a busy decision maker. "
            "Use ONLY the sources. Cite source numbers in square brackets after each claim. "
            "Include concrete numbers when the sources give them. No heading, no preamble."
        )},
        {"role": "user", "content": (
            f"Report: {outline['title']}\nSection: {sec['heading']}\n"
            f"Question to answer: {sec['question']}\n\nSources:\n{format_sources(hits)}"
        )},
    ])
    sections.append((sec["heading"], body.strip()))

draft = "\n\n".join(f"## {h}\n\n{b}" for h, b in sections)

print("3/4 reviewing ...")
review = chat([
    {"role": "system", "content": (
        "You are a strict reviewer. List at most 3 problems in the draft: claims without "
        "a citation, contradictions between sections, or missing risks. One line each. "
        'If the draft is fine, reply exactly "No issues found."'
    )},
    {"role": "user", "content": draft},
], temperature=0)

print("4/4 summarising ...")
summary = chat([
    {"role": "system", "content": (
        "Write a 3-sentence executive summary of this report with a clear recommendation. "
        "Do not add facts that are not in the report."
    )},
    {"role": "user", "content": draft},
])

report = (
    f"# {outline['title']}\n\n"
    f"## Executive summary\n\n{summary.strip()}\n\n"
    f"{draft}\n\n"
    f"## Reviewer notes (automatic)\n\n{review.strip()}\n\n"
    f"---\nGenerated from `{path}`. Numbers in brackets are source chunk ids.\n"
)
with open("report.md", "w", encoding="utf-8") as f:
    f.write(report)
print("\nSaved report.md\n")
print(report)
