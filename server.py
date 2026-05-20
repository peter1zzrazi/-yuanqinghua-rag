"""FastAPI server: RAG-powered chat for 元青花瓷 knowledge base."""

import os
import json

# Persist HuggingFace model cache across container restarts
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "model_cache")

import chromadb
import httpx
from chromadb.utils import embedding_functions
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---- Config ----
DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "yuanqinghua"
API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-b9847d7d142b451db8181a581dc794b5")
API_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com") + "/chat/completions"
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
SYSTEM_PROMPT = (
    "你是一位资深的文物讲解员，专门研究中国陶瓷，尤其是元明清青花瓷文化。"
    "请根据提供的知识库资料回答问题。"
    "回答要简洁、亲切，三五句话以内。"
    "如果知识库中没有相关信息，请诚实告知，不要编造。"
    "回答中可适当提及器型、纹饰、青料、历史背景等专业内容。"
)
N_RETRIEVE = 3

# ---- Init ----
print("Loading embedding model & ChromaDB...")
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
print(f"  Collection '{COLLECTION_NAME}' ready, {collection.count()} documents.")

app = FastAPI(title="元青花瓷 RAG API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---- Models ----
class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


class ChatResponse(BaseModel):
    reply: str


# ---- Helpers ----
def retrieve_context(query: str, n: int = N_RETRIEVE) -> str:
    results = collection.query(query_texts=[query], n_results=n)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    if not docs:
        return ""
    parts = []
    for doc, meta in zip(docs, metas):
        title = meta.get("title", "") if meta else ""
        source = meta.get("source", "") if meta else ""
        header = f"【{title}】" if title else ""
        if source:
            header += f"（来源：{source}）"
        parts.append(f"{header}\n{doc}")
    return "\n\n---\n\n".join(parts)


async def call_deepseek(messages: list[dict]) -> str:
    async with httpx.AsyncClient(timeout=30.0) as client_http:
        resp = await client_http.post(
            API_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {API_KEY}",
            },
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": 0.7,
            },
        )
        data = resp.json()
        if "error" in data:
            return f"【API错误】{data['error'].get('message', str(data['error']))}"
        return data["choices"][0]["message"]["content"]


# ---- Routes ----
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    query = req.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty message")

    # 1. Retrieve relevant chunks
    context = retrieve_context(query)

    # 2. Build messages
    system_content = SYSTEM_PROMPT
    if context:
        system_content += f"\n\n【参考知识库资料】\n{context}"

    messages = [{"role": "system", "content": system_content}]
    for h in req.history:
        role = h.get("role", "user")
        content = h.get("content", "")
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": query})

    # 3. Call LLM
    reply = await call_deepseek(messages)
    return ChatResponse(reply=reply)


@app.get("/api/health")
async def health():
    return {"status": "ok", "documents": collection.count()}
