# Contributing to TITAN

Thanks for your interest in improving TITAN.

## Before contributing

- Read the README and understand the current project status.
- Open an issue or discussion before starting a large feature or architectural change.
- Keep changes focused and explain the problem they solve.
- Do not include API keys, access tokens, passwords, private user data, model checkpoints, or private training corpora in commits or pull requests.

## Development checks

Backend:

```bash
cd backend
pip install -r requirements.txt
python -m pytest -q
```

Frontend:

```bash
cd frontend
npm install
npx tsc --noEmit
npm run build
```

## Pull requests

- Target the `main` branch.
- Describe the motivation, implementation, and user-visible effects.
- Include tests for security-sensitive behavior.
- Do not claim a model or feature is production-ready unless it has been trained, integrated, and tested.
- Preserve existing authentication, conversation history, memory, and voice behavior unless a change explicitly addresses them.

All contributions must follow applicable law and the project's license once one is selected.
