# Connection settings. Any OpenAI-compatible server works; default is local Ollama.
# Override with env vars: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMBED_MODEL
import os

from openai import OpenAI

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("LLM_API_KEY", "ollama")  # ollama ignores the key
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def chat(messages, temperature=0.2, **kwargs):
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=temperature, **kwargs
    )
    return resp.choices[0].message.content


def embed(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]
