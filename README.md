# Titan

Titan is a personal AI assistant designed for research, reasoning, and tool-assisted workflows.

## Architecture

- **Web:** Next.js, React, TypeScript
- **API:** Python, FastAPI
- **Model provider:** OpenAI-compatible Chat Completions API
- **Initial tools:** safe calculator and current server time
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

Set `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL` / `MODEL_NAME` in the backend environment. Set `NEXT_PUBLIC_API_URL` in the frontend environment.

Do not put API keys in frontend variables or commit real secrets.

## Project status

This repository contains the initial working foundation. Authentication, persistent memory, file ingestion, web research, and supervised multi-step workflows are planned for subsequent milestones.
