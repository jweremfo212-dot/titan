import asyncio
import random
from datetime import datetime, timezone
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    frontend_origin: str = "http://localhost:3000"


settings = Settings()
app = FastAPI(title="Titan API", version="0.3.0")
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
    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=503,
            detail="AI provider is not configured. Add GEMINI_API_KEY to the backend environment.",
        )

    contents = [
        {
            "role": "model" if message.role == "assistant" else "user",
            "parts": [{"text": message.content}],
        }
        for message in payload.messages
    ]
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    request_body = {
        "system_instruction": {
            "parts": [{
                "text": (
                    "You are Titan, a capable personal AI assistant. Be accurate, "
                    "clear, and transparent about uncertainty. Do not claim to have "
                    "used tools or accessed data unless that actually happened."
                )
            }]
        },
        "contents": contents,
    }

    # Four total attempts. Retry only transient HTTP statuses and network errors.
    retryable_statuses = {408, 429, 500, 502, 503, 504}
    delays = (1.0, 2.0, 4.0)
    last_error_detail = "The Gemini service did not provide a usable response."

    async with httpx.AsyncClient(timeout=45) as client:
        for attempt in range(4):
            try:
                response = await client.post(
                    url,
                    headers={
                        "x-goog-api-key": settings.gemini_api_key,
                        "Content-Type": "application/json",
                    },
                    json=request_body,
                )

                if response.status_code in retryable_statuses:
                    try:
                        provider_error = response.json().get("error", {}).get("message", "")
                    except (ValueError, AttributeError):
                        provider_error = ""
                    last_error_detail = (
                        f"Gemini API returned HTTP {response.status_code}."
                        + (f" Gemini says: {provider_error}" if provider_error else "")
                    )
                    if attempt < 3:
                        delay = delays[attempt] + random.uniform(0, 0.5)
                        print(
                            f"Gemini transient HTTP {response.status_code}; "
                            f"retry {attempt + 1}/3 in {delay:.2f}s"
                        )
                        await asyncio.sleep(delay)
                        continue
                    break

                response.raise_for_status()
                data = response.json()
                parts = data["candidates"][0]["content"]["parts"]
                reply = "".join(part.get("text", "") for part in parts)
                if not reply:
                    raise ValueError("Gemini returned no text")
                return ChatResponse(reply=reply, model=settings.gemini_model)

            except httpx.HTTPStatusError as exc:
                try:
                    provider_error = exc.response.json().get("error", {}).get("message", "")
                except (ValueError, AttributeError):
                    provider_error = ""
                detail = (
                    f"Gemini API returned HTTP {exc.response.status_code}."
                    + (f" Gemini says: {provider_error}" if provider_error else "")
                )
                raise HTTPException(status_code=502, detail=detail) from exc

            except httpx.RequestError as exc:
                last_error_detail = f"Could not connect to Gemini: {type(exc).__name__}."
                if attempt < 3:
                    delay = delays[attempt] + random.uniform(0, 0.5)
                    print(
                        f"Gemini network error ({type(exc).__name__}); "
                        f"retry {attempt + 1}/3 in {delay:.2f}s"
                    )
                    await asyncio.sleep(delay)
                    continue
                break

            except (KeyError, IndexError, ValueError) as exc:
                raise HTTPException(
                    status_code=502,
                    detail="Gemini returned an unexpected or empty response.",
                ) from exc

    raise HTTPException(
        status_code=502,
        detail=f"Gemini request failed after 4 attempts. {last_error_detail}",
    )
