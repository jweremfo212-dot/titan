# Titan

Titan is a personal AI assistant designed for research, reasoning, and tool-assisted workflows.

## Architecture

- **Web:** Next.js, React, TypeScript
- **API:** Python, FastAPI
- **AI models:** Gemini, DeepSeek, and Qwen through a provider router with automatic failover
- **Web search:** Tavily Search API (keyless mode for initial testing; optional API key)
- **Configuration:** environment variables; secrets must never be committed

## Development

### API

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

### Web

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

Open http://localhost:3000. The API runs at http://localhost:8000.

## Environment

Set `GEMINI_API_KEY` in the backend environment. Optionally set `DEEPSEEK_API_KEY` and `QWEN_API_KEY` to enable additional providers. Configure `DEEPSEEK_MODEL`, `QWEN_MODEL`, and `QWEN_BASE_URL` if needed. Titan's Auto routing uses Gemini first, then falls back to DeepSeek and Qwen when configured. You can also select a provider manually in the chat interface. Set `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`, `TAVILY_API_KEY`, and `FRONTEND_ORIGIN` as needed. Set `NEXT_PUBLIC_API_URL` in the frontend environment.

Get a Gemini API key from https://aistudio.google.com/api-keys. Keep it on the backend: never put it in a `NEXT_PUBLIC_*` variable, frontend code, or a Git commit.

Titan initially uses Tavily's keyless search mode for testing, which is free but rate-limited. For more consistent usage, create a Tavily account and add its API key as the backend-only `TAVILY_API_KEY` environment variable. Tavily's current free Researcher plan includes 1,000 monthly credits and does not require a credit card. See https://docs.tavily.com/documentation/api-credits.

## Project status

The foundation includes multi-provider chat (Gemini, DeepSeek, and Qwen when API keys are configured), automatic provider failover, a web chat interface, a health endpoint, a server-time tool, and opt-in web search with linked sources. Persistent memory, file ingestion, authentication, and supervised multi-step workflows remain planned.

## AETHER Labs model research

The `model/` directory contains the initial AETHER 0.1 research implementation: a small decoder-only Transformer trained from random initialisation, with a character tokenizer, training/validation loop, checkpointing, sampling and tests. See [model/README.md](model/README.md) for setup and usage.

AETHER model development is isolated from Titan's production API and frontend. The initial model is an educational research prototype, not yet an assistant-capable model.
