# Titan

Titan is a personal AI assistant designed for research, reasoning, and tool-assisted workflows.

## Architecture

- **Web:** Next.js, React, TypeScript
- **API:** Python, FastAPI
- **Model provider:** Google Gemini API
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

Set `GEMINI_API_KEY` in the backend environment. Optionally set `GEMINI_MODEL` and `FRONTEND_ORIGIN`. Set `NEXT_PUBLIC_API_URL` in the frontend environment.

Get a Gemini API key from https://aistudio.google.com/api-keys. Keep it on the backend: never put it in a `NEXT_PUBLIC_*` variable, frontend code, or a Git commit.

## Project status

The initial foundation includes a Gemini-powered chat API, a web chat interface, a health endpoint, and a server-time tool. Authentication, persistent memory, file ingestion, web research, and supervised multi-step workflows are planned for subsequent milestones.
