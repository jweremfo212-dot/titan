from datetime import datetime, timezone
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    model_name: str = "gpt-4.1-mini"
    frontend_origin: str = "http://localhost:3000"


settings = Settings()
app = FastAPI(title="Titan API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)


class ChatResponse(BaseModel):
    reply: str
    model: str


@app.get("/health")
async def health():
    return {"status": "ok", "service": "titan-api"}


@app.get("/api/tools/time")
async def get_time():
    return {"utc": datetime.now(timezone.utc).isoformat()}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="AI provider is not configured. Add OPENAI_API_KEY to the backend environment.",
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are Titan, a capable personal AI assistant. Be accurate, "
                "clear, and transparent about uncertainty. Do not claim to have "
                "used tools or accessed data unless that actually happened."
            ),
        },
        *[message.model_dump() for message in payload.messages],
    ]
    url = settings.openai_base_url.rstrip("/") + "/chat/completions"

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": settings.model_name, "messages": messages},
            )
            response.raise_for_status()
            data = response.json()
            reply = data["choices"][0]["message"]["content"]
            if not isinstance(reply, str):
                raise ValueError("Provider returned an unsupported response format")
            return ChatResponse(reply=reply, model=data.get("model", settings.model_name))
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"AI provider returned HTTP {exc.response.status_code}. Check provider settings.",
        ) from exc
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Could not get a valid response from the AI provider.") from exc
