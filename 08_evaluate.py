# python 08_evaluate.py
# Runs the questions from data/eval_set.json through rag.answer and counts passes.
import json

from rag import Index, answer

REFUSAL = "does not say"

index = Index("data/sample_report.txt")
cases = json.load(open("data/eval_set.json", encoding="utf-8"))

passed = 0
for case in cases:
    text, hits = answer(index, case["question"])
    lower = text.lower()
    if case.get("must_refuse"):
        ok = REFUSAL in lower
    else:
        # all expected facts present, and at least one citation
        ok = all(fact.lower() in lower for fact in case["must_include"]) and "[" in text
    passed += ok
    print(("PASS" if ok else "FAIL"), "|", case["question"])
    if not ok:
        print("       answer:   ", text.replace("\n", " ")[:160])
        print("       expected: ", case.get("must_include", "a refusal"))
        print("       retrieved:", [i for i, _, _ in hits])

print(f"\nScore: {passed}/{len(cases)}")
