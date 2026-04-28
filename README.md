# 🎓 Employee Upskilling Platform

An AI-powered system that generates personalised training plans for employees using **CrewAI agents**, **FastAPI**, and **Streamlit**.

---

## 🏗️ Architecture

```
Client Layer (Streamlit UI)
        ↓ HTTPS REST
Service Layer (FastAPI)
        ↓ invokes
Agent Layer (CrewAI — Planner + Recommender)
        ↓ MCP calls
Tooling Layer (3 Python tool functions)
        ↓ reads
Data Layer (CSV files / DB)
```

---

## 📁 Project Structure

```
upskill_project/
├── app/
│   └── main.py            ← Streamlit UI (Tab 1: History, Tab 2: Plan)
├── api/
│   └── main.py            ← FastAPI backend (2 endpoints)
├── agent/
│   └── crew.py            ← CrewAI Planner + Recommender agents
├── mcp_tools/
│   └── tools.py           ← 3 MCP tool functions
├── data/
│   ├── employees.csv
│   ├── courses.csv
│   └── completions.csv
├── tests/
│   └── test_tools.py
├── .env.example
└── requirements.txt
```

---

## ⚡ Quick Start

### Step 1 — Clone & Setup

```bash
# Open VSCode, then open the terminal (Ctrl+`)
cd upskill_project
# Use Python 3.12 (Python 3.13 can fail building tiktoken on Windows)
# Windows:
py -3.12 -m venv .venv
# Mac/Linux:
python3.12 -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Step 2 — Set Environment Variables

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

Get your key at: https://console.anthropic.com

### Step 3 — Configure CrewAI to use Claude

In your `.env` file, CrewAI needs to know to use Anthropic:
```env
ANTHROPIC_API_KEY=sk-ant-...your-key...
```

Then in `agent/crew.py`, set the LLM on each agent:
```python
from crewai import LLM
claude = LLM(model="claude-3-5-sonnet-20241022", api_key=os.getenv("ANTHROPIC_API_KEY"))
# Add  llm=claude  to each Agent(...)
```

### Step 4 — Run the API Server

Open **Terminal 1** in VSCode:
```bash
python -m uvicorn api.main:app --reload --port 8000
```

You should see: `Uvicorn running on http://127.0.0.1:8000`

Test it: http://localhost:8000/docs

### Step 5 — Run the Streamlit UI

Open **Terminal 2** in VSCode (click the `+` button):
```bash
streamlit run app/main.py
```

Browser opens at: http://localhost:8501

---

## 🧪 Running Tests

```bash
pytest tests/test_tools.py -v
```

---

## 🔑 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/learning-history/{employee_id}` | Employee history |
| POST | `/learning-plan` | Generate AI plan |

**Auth:** Bearer token in header → `Authorization: Bearer dev-secret-key-123`

---

## 🗺️ Development Phases

| Phase | What | Status |
|-------|------|--------|
| 1 | Project setup & structure | ✅ Done |
| 2 | Data layer (CSV mock data) | ✅ Done |
| 3 | MCP tools (data fetchers) | ✅ Done |
| 4 | CrewAI agents (Planner + Recommender) | ✅ Done |
| 5 | FastAPI backend | ✅ Done |
| 6 | Streamlit UI (2 tabs) | ✅ Done |
| 7 | Connect & test end-to-end | 🔄 Your turn! |

---

## 🚀 Next Steps (Production Upgrades)

- Replace CSVs with a real PostgreSQL/MySQL database
- Add JWT authentication instead of simple API keys
- Deploy API on AWS/GCP, UI on Streamlit Cloud
- Add email notifications when plans are generated
- Track plan completion & measure upskilling progress
