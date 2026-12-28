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
    gemini_fallback_model: str = "gemini-3.5-flash-lite"
    frontend_origin: str = "http://localhost:3000"


settings = Settings()
app = FastAPI(title="Titan API", version="0.5.0")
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
    web_search: bool = False


class WebSource(BaseModel):
    title: str
    url: str
    domain: str = ""


class ChatResponse(BaseModel):
    reply: str
    model: str
    web_search_used: bool = False
    sources: list[WebSource] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    search_suggestions_html: str | None = None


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
    system_text = (
        "You are Titan, a capable personal AI assistant. Be accurate, clear, "
        "and transparent about uncertainty. Do not claim to have used tools "
        "or accessed data unless that actually happened."
    )
    if payload.web_search:
        system_text += (
            " Web search is enabled. Use Google Search when current, changing, "
            "or externally verifiable information would improve the answer. "
            "Ground factual claims in the retrieved sources, distinguish facts "
            "from uncertainty, and do not invent sources or URLs."
        )

    request_body = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": contents,
    }
    if payload.web_search:
        request_body["tools"] = [{"googleSearch": {}}]

    # Try the primary model first, then a lighter fallback for transient capacity failures.
    models = [settings.gemini_model]
    fallback_model = settings.gemini_fallback_model.strip()
    if fallback_model and fallback_model not in models:
        models.append(fallback_model)

    retryable_statuses = {408, 429, 500, 502, 503, 504}
    delays = (1.0,)
    last_error_detail = "The Gemini service did not provide a usable response."

    async with httpx.AsyncClient(timeout=60) as client:
        for model in models:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent"
            )

            # Two attempts per model: one retry with a short delay.
            for attempt in range(2):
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
                            f"{model} returned HTTP {response.status_code}."
                            + (f" Provider says: {provider_error}" if provider_error else "")
                        )
                        if attempt == 0:
                            delay = delays[attempt] + random.uniform(0, 0.5)
                            print(
                                f"{model} transient HTTP {response.status_code}; "
                                f"retrying once in {delay:.2f}s"
                            )
                            await asyncio.sleep(delay)
                            continue
                        print(f"{model} failed twice; moving to the next configured model.")
                        break

                    response.raise_for_status()
                    data = response.json()
                    candidate = data["candidates"][0]
                    parts = candidate["content"]["parts"]
                    reply = "".join(part.get("text", "") for part in parts)
                    if not reply:
                        raise ValueError("Gemini returned no text")

                    grounding = candidate.get("groundingMetadata") or {}
                    sources = []
                    seen_urls = set()
                    for chunk in grounding.get("groundingChunks", []):
                        web_source = chunk.get("web") or {}
                        source_url = web_source.get("uri", "")
                        if source_url and source_url not in seen_urls:
                            seen_urls.add(source_url)
                            sources.append(
                                WebSource(
                                    title=web_source.get("title") or web_source.get("domain") or source_url,
                                    url=source_url,
                                    domain=web_source.get("domain", ""),
                                )
                            )

                    search_queries = list(dict.fromkeys(
                        query for query in grounding.get("webSearchQueries", [])
                        if isinstance(query, str) and query.strip()
                    ))
                    # Map grounding chunk indexes to the source numbers shown in the UI.
                    source_number_by_chunk = {}
                    for chunk_index, chunk in enumerate(grounding.get("groundingChunks", [])):
                        web_source = chunk.get("web") or {}
                        source_url = web_source.get("uri", "")
                        if source_url:
                            source_number_by_chunk[chunk_index] = next(
                                index for index, source in enumerate(sources, start=1)
                                if source.url == source_url
                            )

                    # Add compact inline references at the end of the exact grounded text segments.
                    for support in sorted(
                        grounding.get("groundingSupports", []),
                        key=lambda item: item.get("segment", {}).get("endIndex", 0),
                        reverse=True,
                    ):
                        end_index = support.get("segment", {}).get("endIndex")
                        if not isinstance(end_index, int) or not 0 <= end_index <= len(reply):
                            continue
                        reference_numbers = sorted({
                            source_number_by_chunk[index]
                            for index in support.get("groundingChunkIndices", [])
                            if index in source_number_by_chunk
                        })
                        if reference_numbers:
                            marker = " [" + ", ".join(str(number) for number in reference_numbers) + "]"
                            reply = reply[:end_index] + marker + reply[end_index:]

                    search_entry_point = grounding.get("searchEntryPoint") or {}
                    search_suggestions_html = search_entry_point.get("renderedContent")
                    return ChatResponse(
                        reply=reply,
                        model=model,
                        web_search_used=bool(payload.web_search and (sources or search_queries or search_suggestions_html)),
                        sources=sources,
                        search_queries=search_queries,
                        search_suggestions_html=search_suggestions_html,
                    )

                except httpx.HTTPStatusError as exc:
                    try:
                        provider_error = exc.response.json().get("error", {}).get("message", "")
                    except (ValueError, AttributeError):
                        provider_error = ""
                    detail = (
                        f"{model} returned HTTP {exc.response.status_code}."
                        + (f" Provider says: {provider_error}" if provider_error else "")
                    )
                    raise HTTPException(status_code=502, detail=detail) from exc

                except httpx.RequestError as exc:
                    last_error_detail = f"Could not connect to {model}: {type(exc).__name__}."
                    if attempt == 0:
                        delay = delays[attempt] + random.uniform(0, 0.5)
                        print(
                            f"{model} network error ({type(exc).__name__}); "
                            f"retrying once in {delay:.2f}s"
                        )
                        await asyncio.sleep(delay)
                        continue
                    print(f"{model} network request failed twice; moving to the next configured model.")
                    break

                except (KeyError, IndexError, ValueError) as exc:
                    raise HTTPException(
                        status_code=502,
                        detail=f"{model} returned an unexpected or empty response.",
                    ) from exc

    raise HTTPException(
        status_code=502,
        detail=f"All configured Gemini models failed. {last_error_detail}",
    )
