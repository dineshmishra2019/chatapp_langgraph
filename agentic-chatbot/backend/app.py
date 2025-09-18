from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from .graph import run_graph
from .devops_agent import generate_pipeline

load_dotenv()

app = FastAPI(title="Agentic Chatbot API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    used_model: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        reply, used = run_graph([m.model_dump() for m in req.messages], provider="ollama", model=req.model)
        return ChatResponse(response=reply, used_model=used)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model error: {e}")


class PipelineRequest(BaseModel):
    vendor: Literal["github", "gitlab", "jenkins"]
    project_name: str
    language: str
    framework: str
    commands: str


class PipelineResponse(BaseModel):
    pipeline: str


@app.post("/devops/pipeline", response_model=PipelineResponse)
async def devops_pipeline(req: PipelineRequest):
    try:
        content = generate_pipeline(req.vendor, req.project_name, req.language, req.framework, req.commands)
        return PipelineResponse(pipeline=content)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"DevOps agent error: {e}")
