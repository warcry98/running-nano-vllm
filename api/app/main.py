from __future__ import annotations
import os
import uuid
from datetime import datetime
from typing import List, Optional, Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import sqlalchemy as sa
from sqlalchemy import text, String, DateTime
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import declarative_base, Mapped, mapped_column, sessionmaker
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import BIGINT

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://chatuser:chatpass@localhost:5432/chatdb")
NANO_VLLM_URL = os.getenv("NANO_VLLM_URL", "http://localhost:8001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()

class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(
        sa.BigInteger().with_variant(BIGINT(), "postgresql"),
        sa.Identity(always=False),
        primary_key=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow, index=True)
    conversation_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(String)
    embedding: Mapped[List[float]] = mapped_column(Vector(EMBEDDING_DIM))

app = FastAPI(title="nano-vLLM + pgvector POC")

class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    system_prompt: Optional[str] = None
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7

class ChatResponse(BaseModel):
    conversation_id: str
    reply: str

class SearchRequest(BaseModel):
    conversation_id: str
    query: str
    top_k: int = 5

async def nano_embed(text: str) -> List[float]:
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{NANO_VLLM_URL}/v1/embeddings", json={"input": text, "model": os.getenv("NANO_EMBED_MODEL_ID", "")})
        if r.status_code != 200:
            raise HTTPException(502, f"nano-vLLM embeddings error: {r.text}")
        data = r.json()
        # OpenAI-like: {data: [{embedding: [...]}]} or {data: {embedding: [...]}}
        if isinstance(data.get("data"), list):
            return data["data"][0]["embedding"]
        return data.get("data", {}).get("embedding", [])

async def nano_generate(prompt: str, max_tokens: int = 512, temperature: float = 0.7, system: Optional[str] = None) -> str:
    headers = {"Content-Type": "application/json"}
    body = {
        "model": os.getenv("NANO_MODEL_NAME", "tinyllama"),
        "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    print(body)
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{NANO_VLLM_URL}/v1/chat/completions", json=body, headers=headers)
        print(r.json())
        if r.status_code != 200:
            raise HTTPException(502, f"nano-vLLM chat error: {r.text}")
        j = r.json()
        return j["choices"][0]["message"]["content"].strip()

async def save_message(session: AsyncSession, conversation_id: str, role: str, content: str):
    emb = await nano_embed(content)
    msg = Message(conversation_id=conversation_id, role=role, content=content, embedding=emb)
    session.add(msg)

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    async with AsyncSessionLocal() as session:
        await save_message(session, req.conversation_id, "user", req.message)
        reply = await nano_generate(req.message, req.max_tokens or 512, req.temperature or 0.7, req.system_prompt)
        await save_message(session, req.conversation_id, "assistant", reply)
        await session.commit()
        return ChatResponse(conversation_id=req.conversation_id, reply=reply)

@app.post("/search")
async def search(req: SearchRequest)-> list[dict[str, Any]]:
    query_emb = await nano_embed(req.query)
    async with AsyncSessionLocal() as session:
        q = text(
            """
            SELECT id, role, content,
                    1 - (embedding <=> :qemb) AS score
            FROM messages
            WHERE converation_id = :cid
            ORDER BY embedding <=> :qemb
            LIMIT :k
            """
        )
        rows = (await session.execute(q.bindparams(
            qemb=query_emb,
            cid=req.conversation_id,
            k=req.top_k
        ))).mappings().all()

        return [
            {
                "id": str(r["id"]),
                "role": r["role"],
                "content": r["content"],
                "score": float(r["score"])
            } for r in rows
        ]

@app.get("/healthz")
async def healthz() -> dict[str, bool]:
    return { "ok": True }