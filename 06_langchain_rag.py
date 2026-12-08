# python 06_langchain_rag.py [file] [question ...]
# Same thing as rag.py, but with LangChain and a Chroma database on disk.
import sys

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from llm import API_KEY, BASE_URL, EMBED_MODEL, MODEL
from rag import ANSWER_PROMPT, load_text

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_report.txt"
questions = sys.argv[2:] or [
    "How many students used the tutor and what happened to exam pass rates?",
    "How much did the pilot cost per student?",
]

llm = ChatOpenAI(model=MODEL, base_url=BASE_URL, api_key=API_KEY, temperature=0)
embeddings = OpenAIEmbeddings(
    model=EMBED_MODEL, base_url=BASE_URL, api_key=API_KEY,
    # without this langchain sends token ids instead of text, and ollama rejects them
    check_embedding_ctx_length=False,
)

splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
chunks = splitter.split_text(load_text(path))

store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)
store.reset_collection()  # drop this line to keep what was indexed before
store.add_texts(chunks, metadatas=[{"source": path, "chunk": i} for i in range(len(chunks))])
print(f"{len(chunks)} chunks stored in ./chroma_db\n")

prompt = ChatPromptTemplate.from_messages([
    ("system", ANSWER_PROMPT),
    ("human", "Sources:\n{sources}\n\nQuestion: {question}"),
])
chain = prompt | llm

for q in questions:
    docs = store.similarity_search(q, k=3)
    sources = "\n\n".join(f"[{d.metadata['chunk']}] {d.page_content}" for d in docs)
    reply = chain.invoke({"sources": sources, "question": q})
    print("Q:", q)
    print("A:", reply.content)
    print("   retrieved chunks:", [d.metadata["chunk"] for d in docs], "\n")
