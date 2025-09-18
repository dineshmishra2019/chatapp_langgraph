## Agentic Chatbot (Streamlit + FastAPI + LangGraph + Ollama)

A simple agentic AI chatbot with a Streamlit frontend and a FastAPI backend powered by LangGraph.
The backend uses a locally hosted Ollama model (Mistral) by default.

### Architecture
- Frontend: Streamlit (`streamlit_app.py`)
- Backend: FastAPI (`backend/app.py`) invoking a LangGraph agent (`backend/graph.py`)
- LLM: Ollama `mistral` at `http://localhost:11434`
- Optional tool: Tavily web search (set `TAVILY_API_KEY` to enable)

### Prerequisites
- Python 3.10+
- Ollama installed and running locally
  - Install: https://ollama.com
  - Start service: `ollama serve` (port 11434 by default)
  - Pull model: `ollama pull mistral`

### Setup
```bash
cd /home/dinesh/Projects/agentic-chatbot
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
cp .env.example .env  # optional; then edit
```

If you changed the backend to use Ollama, ensure the dependency for ChatOllama is available.
If missing, install:
```bash
pip install langchain-ollama
```

### Configuration
Backend reads environment variables (primarily for optional features):
- OLLAMA_MODEL: default `mistral`
- MODEL_TEMPERATURE: default `0.2`
- TAVILY_API_KEY: to enable web search tool

Note: If you prefer OpenAI/OpenRouter instead of Ollama, set `OPENAI_API_KEY` and `OPENAI_BASE_URL` then adjust `backend/graph.py` to use `ChatOpenAI`.

### Run
1) Start the backend (from project root):
```bash
source .venv/bin/activate
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

2) In a separate terminal, start Streamlit:
```bash
source .venv/bin/activate
streamlit run streamlit_app.py --server.port 8501
```

Open the app at: http://localhost:8501

### Troubleshooting
- 500 errors from backend when chatting:
  - Ensure `ollama serve` is running and `ollama pull mistral` completed.
  - Ensure `langchain-ollama` is installed if using `ChatOllama` in `backend/graph.py`.
  - Check backend logs where uvicorn is running for stack traces.
- Cannot import `backend` when running uvicorn:
  - Run uvicorn from the project root: `cd /home/dinesh/Projects/agentic-chatbot`
- Health check:
  - `curl http://localhost:8000/health` should return `{ "status": "ok" }`.
