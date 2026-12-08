# genai-in-action

Code for my talk "Building Practical Applications with Generative AI and LLMs"
(UNIMAS x MIPT Global Classroom, 9 Dec 2026).

Everything runs on a laptop with a local model through Ollama. No GPU and no paid API needed.
You only need basic Python.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Install Ollama (https://ollama.com) and pull two models:

    ollama pull qwen3:8b
    ollama pull nomic-embed-text

The 8b model wants about 8 GB of RAM. On a weaker machine use `qwen2.5:3b` and set
`LLM_MODEL=qwen2.5:3b`.

To use a hosted API instead of Ollama, set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`
and `EMBED_MODEL`. Any OpenAI-compatible provider should work, see `llm.py`.

## Files

Plain Python first:

- `01_basics.py`: a call, a system prompt, streaming, JSON output checked with pydantic
- `02_document_analysis.py`: questions over a document, answers with citations (RAG)
- `03_research_assistant.py`: an agent with two tools, arXiv search and local document search
- `04_report_generator.py`: outline, sections, review, writes `report.md`

Then the same ideas with libraries:

- `05_web_app.py`: Streamlit app, upload a file and chat with it
- `06_langchain_rag.py`: demo 2 on LangChain + Chroma
- `07_langchain_agent.py`: demo 3 on LangChain `create_agent`
- `08_evaluate.py`: runs 10 test questions from `data/eval_set.json` and prints a score

`llm.py` has the client and settings, `rag.py` has chunking and search.
`data/sample_report.txt` is a made-up report (all numbers invented) so the demos work out of the box.

## Running

    python 01_basics.py
    python 02_document_analysis.py
    python 02_document_analysis.py paper.pdf "What is the main contribution?"
    python 03_research_assistant.py "your question"
    python 04_report_generator.py paper.pdf "Summary for a newcomer"
    streamlit run 05_web_app.py
    python 06_langchain_rag.py
    python 07_langchain_agent.py
    python 08_evaluate.py

## Common problems

- `Connection refused`: Ollama is not running, or `LLM_BASE_URL` is wrong.
- `model not found`: run `ollama pull` for that model.
- `does not support tools` in demos 3 and 7: pick a model with tool calling, qwen2.5 has it.
- JSON or pydantic error in demos 1 and 4: the model returned broken JSON, run it again.
  Small models do this more often.
- Slow answers: the model is on CPU. Try the 3b model.

## Things to try

1. Change `max_chars` in `rag.py` to 200, then 3000. Run `08_evaluate.py` each time and compare.
2. Remove the "ONLY the sources" rule from `ANSWER_PROMPT`. Which tests fail now?
3. Add a third tool to demo 3, for example a calculator.
4. In demo 4, pass the reviewer notes back to the writer and regenerate the weak section.
5. Write your own `eval_set.json` for your own document.
6. In demo 5, send the last few chat messages to the model so follow-up questions work.

## Project ideas

- A course assistant over lecture notes (start from demos 5 and 6, load a folder of PDFs)
- A literature review helper (demos 3 and 4, add a tool that downloads a paper)
- A survey analyser (demo 1, read a CSV and classify each row)
- A lab report checker (demo 4, put the rubric into the reviewer prompt)
- An FAQ bot for a student office (demos 5 and 8)

Docs: https://docs.langchain.com, https://docs.streamlit.io, https://docs.trychroma.com, https://ollama.com/library
