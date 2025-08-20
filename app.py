# FastAPI e utilitários HTTP/SSE
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

# Validação de payload de entrada
from pydantic import BaseModel

# Assíncrono e utilidades
import asyncio
import uuid
import os
import httpx
import json

# Carrega variáveis de ambiente de um arquivo .env (HF_TOKEN, HF_MODEL, OLLAMA_MODEL, PROVIDER, etc.)
from dotenv import load_dotenv
load_dotenv()

# Metadados da aplicação FastAPI
app = FastAPI(title="SSE Chat Backend", version="0.2.0")

# ###############################################
# Configuração de CORS
# ###############################################
# Domínios permitidos a consumir a API no browser
ALLOWED_ORIGINS = [
    "http://localhost:3000",  # frontend local (Next)
    "https://app.com",        # produção (exemplo)
]

# Middleware para habilitar CORS e cookies (allow_credentials=True)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ###############################################
# Armazenamento temporário de prompts por chat_id
# ###############################################
# Simples dicionário em memória só para demo. Em produção,
# prefira uma store externa (Redis) caso precise escalar horizontalmente.
PENDING: dict[str, str] = {}

# ###############################################
# Modelos de entrada/saída (Pydantic)
# ###############################################
class StartPayload(BaseModel):
    prompt: str

# ###############################################
# Rota para iniciar o chat: recebe prompt e retorna um ID
# ###############################################
@app.post("/api/chat/start")
async def start_chat(payload: StartPayload):
    # Sanitiza a entrada
    prompt = (payload.prompt or "").strip()
    if not prompt:
        # HTTP 400 se vier vazio
        raise HTTPException(status_code=400, detail="prompt vazio")

    # Gera um ID único e guarda o prompt para consumo posterior no SSE
    chat_id = str(uuid.uuid4())
    PENDING[chat_id] = prompt

    # Front usará esse id para abrir o stream SSE /sse/chat?id=<id>
    return {"id": chat_id}

# ============================================================================
# Provedores de "IA": fake (mock), Ollama (local) e Hugging Face (Inference API)
# ============================================================================

# ---------------------------
# 1) Gerador fake (mock)
# ---------------------------
async def fake_generate_tokens(prompt: str):
    """
    Simula geração token a token.
    IMPORTANTE: SSE exige linhas no formato "data: <conteúdo>\n\n"
    (duas quebras de linha para separar eventos).
    """
    # Mensagem inicial
    yield f"data: Você perguntou: {prompt}\n\n"
    await asyncio.sleep(0.25)

    # Emite "tokens" em pedaços para a UI mostrar "digitando"
    for token in ["Vamos ", "responder ", "sua ", "pergunta ", "em ", "streaming!"]:
        yield f"data: {token}\n\n"
        await asyncio.sleep(0.15)

    # Sinaliza fim para o cliente
    yield "data: [FIM]\n\n"

# ---------------------------
# 2) Ollama (via HTTP)
# ---------------------------
async def ollama_stream(prompt: str, model: str = None):
    """
    Stream via API HTTP do Ollama (http://localhost:11434/api/generate).
    Vantagem: cross-platform e sem os problemas de subprocesso no Windows.
    Requer:
      - ollama instalado
      - modelo baixado (ex.: 'ollama pull phi3:mini')
    """
    # Modelo padrão via env ou 'phi3:mini'
    model = model or os.getenv("OLLAMA_MODEL", "phi3:mini")

    # Endpoint do servidor do Ollama local
    url = "http://127.0.0.1:11434/api/generate"

    # Payload da geração; 'stream=True' faz o Ollama enviar linhas NDJSON
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        # "options": {"num_predict": 128}  # exemplo de opção
    }

    try:
        # Cliente HTTP assíncrono
        async with httpx.AsyncClient(timeout=None) as client:
            # stream() permite iterar linha a linha (NDJSON de respostas parciais)
            async with client.stream("POST", url, json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    # Cada linha é um objeto JSON com campos como: response, done, etc.
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        # Ignora eventual ruído/cabeçalho
                        continue

                    # Se o Ollama reportar erro no JSON
                    if "error" in data:
                        yield f"data: [erro] Ollama: {data['error']}\n\n"
                        break

                    # 'response' contém o próximo trecho de texto
                    chunk = data.get("response")
                    if chunk:
                        # Envia o trecho para o cliente via SSE
                        yield f"data: {chunk}\n\n"

                    # 'done' True indica que terminou
                    if data.get("done"):
                        break
    except Exception as e:
        # Trata falhas de conexão/timeout/etc.
        yield f"data: [erro] Ollama HTTP: {str(e)}\n\n"

    # Em qualquer caso, finalize com [FIM] para a UI encerrar o stream
    yield "data: [FIM]\n\n"

# ---------------------------
# 3) Hugging Face Inference API (free limitado)
# ---------------------------
async def hf_stream(prompt: str, model: str = None):
    """
    Usa a Hugging Face Inference API.
    - Defina HF_TOKEN no ambiente (.env) para autenticar.
    - 'distilgpt2' como default; 'wait_for_model' evita 503 durante cold start.
    OBS: a free tier geralmente NÃO streama; aqui simulamos streaming
    dividindo o texto retornado em palavras.
    """
    # Lê modelo/token do ambiente se não vier na query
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
            # 404 normalmente significa nome incorreto / gated / não habilitado na sua conta
            if resp.status_code == 404:
                yield f"data: [erro] HF 404: modelo '{model}' não encontrado/indisponível na Inference API. Tente 'distilgpt2' ou verifique permissões/licenças.\n\n"
                yield "data: [FIM]\n\n"
                return

            # Levanta outras falhas HTTP (401, 5xx, etc.)
            resp.raise_for_status()

            # Resposta geralmente é uma lista com 'generated_text'
            data = resp.json()
    except Exception as e:
        yield f"data: [erro] HF API: {str(e)}\n\n"
        yield "data: [FIM]\n\n"
        return

    # Extrai o texto gerado (formato pode variar conforme modelo)
    if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
        text = data[0]["generated_text"]
    elif isinstance(data, dict) and "generated_text" in data:
        text = data["generated_text"]
    else:
        # Fallback para visualizar o que veio
        text = str(data)

    # Simula streaming token a token para a UI
    for tok in text.split():
        yield f"data: {tok} \n\n"
        await asyncio.sleep(0.03)

    yield "data: [FIM]\n\n"

# ###############################################
# Endpoint SSE: abre o stream de resposta para um chat_id
# ###############################################
@app.get("/sse/chat")
async def sse_chat(request: Request):
    """
    Endpoint SSE (Server-Sent Events).
    - O cliente chama GET /sse/chat?id=<id>&provider=<fake|ollama|hf>&model=<opcional>
    - O servidor escolhe o gerador e faz yield incremental no formato SSE.
    """

    # Recupera o id e valida
    chat_id = request.query_params.get("id")
    if not chat_id or chat_id not in PENDING:
        raise HTTPException(status_code=404, detail="chat id inválido")

    # Recupera e remove o prompt armazenado
    prompt = PENDING.pop(chat_id)

    # Escolha de provedor por query string ou variável de ambiente (default=fake)
    provider = request.query_params.get("provider") or os.getenv("PROVIDER", "fake")
    model = request.query_params.get("model")

    async def event_generator():
        # Tarefa que detecta desconexão do cliente (fecha SSE no servidor)
        disconnect_task = asyncio.create_task(request.is_disconnected())

        # Seleciona o gerador conforme provider
        if provider == "ollama":
            gen = ollama_stream(prompt, model=model)
        elif provider == "hf":
            gen = hf_stream(prompt, model=model)
        else:
            gen = fake_generate_tokens(prompt)

        try:
            # Encaminha cada chunk gerado para o cliente,
            # interrompendo caso o cliente desconecte
            async for chunk in gen:
                if disconnect_task.done() and disconnect_task.result():
                    break
                yield chunk
        finally:
            # Cancela a task de desconexão ao encerrar o stream
            disconnect_task.cancel()

    # Devolve uma resposta com content-type SSE e corpo assíncrono
    # DICA: em produção, pode ser útil adicionar headers:
    #   - "Cache-Control": "no-cache"
    #   - "X-Accel-Buffering": "no" (Nginx) para evitar buffering
    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Health check simples
@app.get("/health")
async def health():
    return JSONResponse({"ok": True})
