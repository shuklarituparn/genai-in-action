# python 02_document_analysis.py [file] [question ...]
# default file is data/sample_report.txt
import sys

from rag import Index, answer

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_report.txt"
questions = sys.argv[2:] or [
    "How many students used the tutor and what happened to exam pass rates?",
    "What were the main problems found during the pilot?",
    "How much did the pilot cost per student?",
    "Who won the 2026 football world cup?",  # not in the document, should refuse
]

print(f"Indexing {path} ...")
index = Index(path)
print(f"{len(index.chunks)} chunks indexed.\n")

for q in questions:
    text, hits = answer(index, q)
    print("Q:", q)
    print("A:", text)
    print("   retrieved:", ", ".join(f"[{i}] {score:.2f}" for i, score, _ in hits))
    print()
