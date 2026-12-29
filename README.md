# TITAN

TITAN is a personal AI workspace for research, reasoning, and exploration. It combines a Next.js chat interface with a FastAPI backend and Supabase-powered accounts, conversation history, and long-term memory.

> **Project status:** Active development. TITAN is not a production-grade or security-certified service. Review the security notes before deploying an internet-facing instance.

## Features

- Multi-provider chat with Gemini, DeepSeek, and Qwen, including automatic provider routing.
- Optional web search through Tavily with source links.
- Supabase email/password authentication.
- Cloud-synced conversation history and user-controlled long-term memory.
- Browser-native voice input and spoken responses (availability and voice quality depend on the browser/device).
- AETHER 0.2 research code included as an experimental model option. A trained checkpoint and dedicated inference runtime are not included, so AETHER is not currently usable for chat.

## Architecture

- **Frontend:** Next.js 14, React 18, TypeScript
- **Backend:** Python, FastAPI, HTTPX
- **Authentication and data:** Supabase Auth and Postgres with row-level security
- **Model providers:** Gemini, DeepSeek, Qwen
- **Search:** Tavily
- **Research model:** AETHER 0.2 (training/inference scripts; experimental)

## Local development

### Requirements

- Node.js 20 or later
- Python 3.11 or later
- A Supabase project
- At least one supported model provider API key

### 1. Configure the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set the following in `backend/.env`:

- `SUPABASE_URL`: your Supabase project URL.
- `SUPABASE_PUBLISHABLE_KEY`: your Supabase publishable key. The backend uses it only to ask Supabase Auth to validate the user's access token.
- `GEMINI_API_KEY`: required for Gemini and automatic memory extraction.
- Optional provider/search credentials: `DEEPSEEK_API_KEY`, `QWEN_API_KEY`, and `TAVILY_API_KEY`.
- `FRONTEND_ORIGIN`: the exact frontend origin, such as `http://localhost:3000`.

Run the API:

```bash
uvicorn app.main:app --reload --port 8000
```

### 2. Configure the frontend

In a second terminal:

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

Set these frontend variables in `frontend/.env.local`:

- `NEXT_PUBLIC_SUPABASE_URL`: Supabase project URL.
- `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`: Supabase publishable key. Publishable keys are designed for browser use; never put a Supabase secret/service-role key in a `NEXT_PUBLIC_*` variable.
- `NEXT_PUBLIC_API_URL`: backend URL, such as `http://localhost:8000`.

Open http://localhost:3000.

## Authentication and API security

The AI-consuming API routes require a valid Supabase user access token in the `Authorization: Bearer <access-token>` header. The backend validates the token with the Supabase Auth user endpoint. Requests without a valid signed-in session are rejected. A process-local guardrail limits each user to 30 AI API requests per minute; because this limiter is not shared between instances, configure a shared limiter such as Redis before horizontally scaling the backend.

The health and AETHER status endpoints expose service/model status only and do not invoke paid model providers. CORS is configured separately and is not an authentication mechanism.

Keep all model-provider credentials on the backend. Never commit real `.env` files, API keys, database passwords, Supabase secret/service-role keys, private keys, or user data. Rotate any credential that is accidentally exposed.

## Data protection

Conversation and memory records are stored in Supabase and are protected by row-level security policies scoped to the authenticated user. Review the SQL migrations in `supabase/migrations` before deploying to a new project. Do not disable RLS to work around access errors.

## Tests

Backend tests:

```bash
cd backend
python -m pytest -q
```

Frontend type-check and production build:

```bash
cd frontend
npx tsc --noEmit
npm run build
```

## AETHER 0.2 research code

See [model/AETHER_TITAN_EXPERIMENT.md](model/AETHER_TITAN_EXPERIMENT.md). AETHER requires a training corpus and a trained checkpoint. Do not treat the model selector as evidence that a trained assistant is available.

## License

No license has been selected yet. Until a license is added, the default copyright rules apply and others do not automatically receive permission to reuse, modify, or redistribute this code.
