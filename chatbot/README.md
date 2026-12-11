# Portfolio AI chat (Python + Google Gemini)

A small FastAPI backend that powers the "Ask about Aritra" chat bubble on the portfolio.
It answers only from [portfolio_data.md](portfolio_data.md). Update that file whenever the site or CV changes.

## Run locally

```bash
cd chatbot
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # then put your Gemini API key in .env
uvicorn app:app --reload --port 8000
```

Open http://localhost:8000. The backend serves the portfolio too, so the chat works with no extra setup.
Get a Gemini API key at https://aistudio.google.com/apikey.

## Deploy

GitHub Pages can only host static files, so the Python backend needs a separate host,
for example Render, Railway, Fly.io or Azure App Service.

1. Deploy the `chatbot/` folder with start command `uvicorn app:app --host 0.0.0.0 --port $PORT`.
2. Set these environment variables on the host:
   - `GEMINI_API_KEY`
   - `ALLOWED_ORIGINS=https://<your-portfolio-domain>`
3. In `index.html`, set `CHAT_API_BASE` (in the "AI chat assistant" script) to the backend's URL,
   for example `'https://aritra-chat.onrender.com'`.

## Settings (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `CHAT_MODEL` | `gemini-2.5-flash` | Gemini model, e.g. `gemini-2.5-flash-lite` (cheaper) or `gemini-2.5-pro` (stronger). |
| `CHAT_MAX_TOKENS` | `4096` | Maximum reply length. |
| `RATE_LIMIT_PER_10_MIN` | `20` | Messages allowed per visitor IP every 10 minutes. |
| `ALLOWED_ORIGINS` | localhost | Comma-separated sites allowed to call the API. |

The API key stays on the server and is never sent to the browser. `.env` is git-ignored.
