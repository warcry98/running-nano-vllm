from __future__ import annotations
import os
from pathlib import Path
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer

MODEL_ID = os.getenv("MODEL_ID", "TinyLlama_TinyLlama-1.1B-Chat-v1.0")
EMBED_MODEL_ID = os.getenv("EMBED_MODEL_ID", "intfloat_e5-small-v2")
CACHE_DIR = os.getenv("HF_CACHE_DIR", "../models")

_text_pipe = None
_embed_model = None

app = FastAPI(title="nano-vLLM compatible server (OpenAI-ish)")

class ChatMsg(BaseModel):
    role: str
    content: str

class ChatBody(BaseModel):
    model: str | None = None
    messages: List[ChatMsg]
    temperature: float = 0.7
    max_tokens: int = 512
    stream: bool = False

class EmbeddingsBody(BaseModel):
    input: str | List[str]
    model: str | None = None


def get_text_pipe():
    global _text_pipe
    if _text_pipe is None:
        local_dir = Path(CACHE_DIR) / MODEL_ID
        model_source = str(local_dir) if local_dir.exists() else MODEL_ID
        tok = AutoTokenizer.from_pretrained(model_source)
        mdl = AutoModelForCausalLM.from_pretrained(model_source, torch_dtype="auto")
        _text_pipe = pipeline("text-generation", model=mdl, tokenizer=tok, device_map="auto")
    return _text_pipe


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        local_dir = Path(CACHE_DIR) / EMBED_MODEL_ID
        model_source = str(local_dir) if local_dir.exists() else EMBED_MODEL_ID
        _embed_model = SentenceTransformer(
            model_source, 
            cache_folder=CACHE_DIR,
        )
    return _embed_model

@app.get("/")
async def root():
    return {"ok": True, "model": Path(CACHE_DIR) / MODEL_ID, "embed_model": Path(CACHE_DIR) / EMBED_MODEL_ID}

@app.post("/v1/chat/completions")
async def chat_completions(body: ChatBody):
    user_content = "/n".join([m.content for m in body.messages if m.role == "user"]) or body.messages[-1].content
    pipe = get_text_pipe()
    prompt = user_content
    out = pipe(prompt, max_new_tokens=body.max_tokens, do_sample=True, temperature=body.temperature, pad_token_id=pipe.tokenizer.eos_token_id)
    text = out[0]["generated_text"]
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    return {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "model": body.model or MODEL_ID,
    }

@app.post("/v1/embeddings")
async def embeddings(body: EmbeddingsBody):
    model = get_embed_model()
    inputs = body.input if isinstance(body.input, list) else [body.input]
    vecs = model.encode(inputs, convert_to_numpy=True).tolist()
    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
    return {"object": "list", "data": data, "model": body.model or EMBED_MODEL_ID}