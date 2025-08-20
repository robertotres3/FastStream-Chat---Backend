
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import asyncio
import uuid
import os
import httpx
import json
from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="SSE Chat Backend", version="0.2.0")

# Ajuste as ORIGENS permitidas conforme seu ambiente
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "https://app.com",  # produção (exemplo)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Memória simples para requests em andamento (apenas para demo)
PENDING: dict[str, str] = {}

class StartPayload(BaseModel):
    prompt: str

@app.post("/api/chat/start")
async def start_chat(payload: StartPayload):
    prompt = (payload.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt vazio")
    chat_id = str(uuid.uuid4())
    PENDING[chat_id] = prompt
    return {"id": chat_id}

# ---------- IA providers (fake, ollama, huggingface) ----------

async def fake_generate_tokens(prompt: str):
    # Simula geração token a token (substitua pela sua IA)
    yield f"data: Você perguntou: {prompt}\n\n"
    await asyncio.sleep(0.25)
    for token in ["Vamos ", "responder ", "sua ", "pergunta ", "em ", "streaming!"]:
        yield f"data: {token}\n\n"
        await asyncio.sleep(0.15)
    yield "data: [FIM]\n\n"



async def ollama_stream(prompt: str, model: str = None):
    """
    Usa a API HTTP do Ollama (http://localhost:11434/api/generate) com stream.
    É cross-platform e evita problemas do asyncio+subprocess no Windows.
    """
    model = model or os.getenv("OLLAMA_MODEL", "phi3:mini")
    url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        # "options": {"num_predict": 128}  # opcional
    }

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:
                        yield f"data: [erro] Ollama: {data['error']}\n\n"
                        break
                    chunk = data.get("response")
                    if chunk:
                        # envia o chunk como SSE
                        yield f"data: {chunk}\n\n"
                    if data.get("done"):
                        break
    except Exception as e:
        yield f"data: [erro] Ollama HTTP: {str(e)}\n\n"

    yield "data: [FIM]\n\n"


async def hf_stream(prompt: str, model: str = None):
    """
    Hugging Face Inference API (free limitado).
    Defina HF_TOKEN no ambiente. Usamos 'distilgpt2' por padrão
    e pedimos wait_for_model para evitar 503/model loading.
    """
    import os, httpx, asyncio

    model = model or os.getenv("HF_MODEL", "distilgpt2")
    token = os.getenv("HF_TOKEN")
    if not token:
        yield "data: [erro] Defina a variável de ambiente HF_TOKEN para usar a Hugging Face Inference API.\n\n"
        yield "data: [FIM]\n\n"
        return

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 128,
            "return_full_text": False,
        },
        "options": {
            "wait_for_model": True,   # evita 503 de cold start
            "use_cache": False
        }
    }

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(
                f"https://api-inference.huggingface.co/models/{model}",
                headers=headers,
                json=payload
            )
            if resp.status_code == 404:
                # Modelo não disponível para sua conta/token ou nome incorreto
                yield f"data: [erro] HF 404: modelo '{model}' não encontrado/indisponível na Inference API. Tente 'distilgpt2' ou verifique permissões/licenças.\n\n"
                yield "data: [FIM]\n\n"
                return
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        yield f"data: [erro] HF API: {str(e)}\n\n"
        yield "data: [FIM]\n\n"
        return

    # Extrai texto (formatos variam por modelo)
    if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
        text = data[0]["generated_text"]
    elif isinstance(data, dict) and "generated_text" in data:
        text = data["generated_text"]
    else:
        # Fallback genérico
        text = str(data)

    for tok in text.split():
        yield f"data: {tok} \n\n"
        await asyncio.sleep(0.03)
    yield "data: [FIM]\n\n"

# --------------- SSE endpoint ---------------

@app.get("/sse/chat")
async def sse_chat(request: Request):
    chat_id = request.query_params.get("id")
    if not chat_id or chat_id not in PENDING:
        raise HTTPException(status_code=404, detail="chat id inválido")

    prompt = PENDING.pop(chat_id)
    provider = request.query_params.get("provider") or os.getenv("PROVIDER", "fake")
    model = request.query_params.get("model")

    async def event_generator():
        disconnect_task = asyncio.create_task(request.is_disconnected())
        # escolhe provider
        if provider == "ollama":
            gen = ollama_stream(prompt, model=model)
        elif provider == "hf":
            gen = hf_stream(prompt, model=model)
        else:
            gen = fake_generate_tokens(prompt)

        try:
            async for chunk in gen:
                if disconnect_task.done() and disconnect_task.result():
                    break
                yield chunk
        finally:
            disconnect_task.cancel()

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/health")
async def health():
    return JSONResponse({"ok": True})
