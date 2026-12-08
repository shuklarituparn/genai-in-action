# python 01_basics.py
# plain call, system prompt, streaming, JSON output
import json

from pydantic import BaseModel

from llm import MODEL, chat, client

QUESTION = "Explain what a vector embedding is in two sentences."

print("=== 1. Plain call ===")
print(chat([{"role": "user", "content": QUESTION}]))

print("\n=== 2. Same question, with a system prompt ===")
print(chat([
    {"role": "system", "content": (
        "You are a teaching assistant for first-year students. "
        "Use one everyday analogy. No jargon. Maximum 50 words."
    )},
    {"role": "user", "content": QUESTION},
]))

print("\n=== 3. Streaming ===")
stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Name three uses of LLMs in a university."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()

print("\n=== 4. Structured output (JSON) ===")
FEEDBACK = (
    "The course was great but the labs were too long and the cluster was down "
    "twice. Lecturer explained things clearly. Would recommend."
)
raw = chat(
    [
        {"role": "system", "content": (
            "Extract information from student feedback. Reply with JSON only, "
            'using exactly these keys: "sentiment" (positive, negative or mixed), '
            '"praise" (list of strings), "complaints" (list of strings), '
            '"would_recommend" (true or false).'
        )},
        {"role": "user", "content": FEEDBACK},
    ],
    temperature=0,
    response_format={"type": "json_object"},
)


class Feedback(BaseModel):
    sentiment: str
    praise: list[str]
    complaints: list[str]
    would_recommend: bool


# fails loudly if the model returned something else
data = Feedback.model_validate_json(raw)
print(json.dumps(data.model_dump(), indent=2))
print("Complaints found:", len(data.complaints))
