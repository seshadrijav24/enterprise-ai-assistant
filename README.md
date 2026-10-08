# Enterprise Knowledge & Oracle Data Assistant

An AI application that answers natural-language questions using **RAG** over
enterprise documents, **Oracle Database** data via an **MCP** server, and an
**LLM** for reasoning — orchestrated with **LangGraph**.

> **Build status:** Phase 1 of 10 complete.
> The project skeleton, configuration, schemas, logging, API skeleton,
> VS Code setup, and tests are in place. The AI features are added in
> Phases 2–10.

---

## Architecture

```
User
 │
 ▼
Web UI (Streamlit)  ──────────────►  Python AI Application (FastAPI)
                                            │
                                            ▼
                                      LLM / Agent  (LangGraph)
                                            │
                        ┌───────────────────┴───────────────────┐
                        ▼                                       ▼
                  RAG pipeline                            MCP Client
              (load → chunk → embed →                     (calls tools)
               vector search → rerank)                          │
                        │                                       ▼
                        ▼                             ┌──────────────────┐
                 Vector DB (Chroma,                   │  MCP Server      │
                 local for development)               │  Oracle tools:   │
                                                      │  • get_schema    │
                                                      │  • get_table_... │
                                                      │  • execute_read..│
                                                      │  • search_emp... │
                                                      │  • search_cust...│
                                                      └────────┬─────────┘
                                                               ▼
                                                       Oracle Database
                                                     (read-only user)
```

**Security principle:** the LLM never touches Oracle directly. It can only
call the MCP tools, which validate every request and run under a read-only
Oracle user. Credentials live in `.env` and are never sent to the model.

---

## Project structure

```
enterprise-ai-assistant/
├── app/
│   ├── main.py                 # FastAPI application factory  ✅ Phase 1
│   ├── config.py               # Pydantic Settings (all env vars)  ✅ Phase 1
│   ├── logging_config.py       # Structured logging + secret redaction  ✅ Phase 1
│   ├── api/
│   │   └── routes.py           # /api/health, /api/config/status, /api/ask  ✅ Phase 1
│   ├── agent/
│   │   ├── graph.py            # LangGraph workflow            ⏳ Phase 6
│   │   ├── state.py            # Agent state definition        ⏳ Phase 6
│   │   └── nodes.py            # classify / retrieve / reason  ⏳ Phase 6
│   ├── rag/
│   │   ├── loader.py           # PDF/DOCX/TXT/MD loading       ⏳ Phase 2
│   │   ├── chunker.py          # split into overlapping chunks ⏳ Phase 2
│   │   ├── embeddings.py       # OpenAI embeddings             ⏳ Phase 2
│   │   ├── vectorstore.py      # Chroma wrapper                ⏳ Phase 2
│   │   └── retriever.py        # search + rerank + citations   ⏳ Phase 3
│   ├── mcp/
│   │   └── client.py           # MCP client                    ⏳ Phase 5
│   └── models/
│       └── schemas.py          # Shared Pydantic contracts     ✅ Phase 1
├── mcp_server/
│   ├── server.py               # MCP server entry point        ⏳ Phase 4
│   ├── oracle.py               # Connection pool               ⏳ Phase 4
│   ├── tools.py                # The five MCP tools            ⏳ Phase 4
│   └── security.py             # SQL validation (SELECT only)  ⏳ Phase 4
├── documents/
│   └── hr_leave_policy.md      # Sample document for RAG       ✅ Phase 1
├── tests/
│   ├── test_config.py          # Phase 1 tests                 ✅ Phase 1
│   ├── test_rag.py             #                               ⏳ Phase 9
│   ├── test_oracle.py          #                               ⏳ Phase 9
│   └── test_agent.py           #                               ⏳ Phase 9
├── .vscode/                    # Editor config + debug profiles ✅ Phase 1
├── .env.example                # Environment template          ✅ Phase 1
├── .gitignore                  # Keeps .env out of Git         ✅ Phase 1
├── requirements.txt            # Dependencies                  ✅ Phase 1
├── pyproject.toml              # Packaging + tool config       ✅ Phase 1
└── README.md
```

---

## Requirements

- **Python 3.12+**
- An **OpenAI API key** (for Phases 2+)
- **Oracle Database** reachable from your machine (for Phase 4+).
  If you don't have one, see *"No Oracle? Use these options"* below.
- **VS Code** with the extensions in `.vscode/extensions.json`

---

## Setup

### 1. Create and activate a virtual environment

**PowerShell (Windows):**
```powershell
cd enterprise-ai-assistant
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by execution policy, run this once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**macOS / Linux:**
```bash
cd enterprise-ai-assistant
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `oracledb` runs in **thin mode**, so no Oracle Instant Client install is
> needed. If you use a wallet / Oracle Cloud ADB, you will add that later.

### 3. Create your `.env`

```powershell
Copy-Item .env.example .env
```

Then edit `.env` and fill in at least `OPENAI_API_KEY`.
Oracle values can stay blank for now — Phase 1 only warns about them.

### 4. Open in VS Code

```powershell
code .
```

Select the interpreter: **Ctrl+Shift+P → Python: Select Interpreter → `.venv`**.
The debug profiles in `.vscode/launch.json` (FastAPI, Streamlit, MCP server,
Pytest) become available in the Run & Debug panel.

---

## Run the application (Phase 1)

Start the API:

```powershell
uvicorn app.main:app --reload
```

Then open:

| URL | Purpose |
|---|---|
| http://127.0.0.1:8000/ | Landing response |
| http://127.0.0.1:8000/docs | Interactive Swagger UI |
| http://127.0.0.1:8000/api/health | Liveness check |
| http://127.0.0.1:8000/api/config/status | Is `.env` loaded? What's missing? |

Check configuration:
```powershell
curl http://127.0.0.1:8000/api/config/status
```

## Run the tests

```powershell
python -m pytest -v
```

Expected (Phase 1): all tests pass, in a couple of seconds.

---

## Environment variables

| Variable | Purpose | Required in Phase 1 |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI key for LLM + embeddings | Warned |
| `LLM_MODEL` | Chat model, default `gpt-4o-mini` | No |
| `EMBEDDING_MODEL` | Embedding model, default `text-embedding-3-small` | No |
| `ORACLE_USER` / `ORACLE_PASSWORD` / `ORACLE_DSN` | Oracle connection (MCP server only) | Warned |
| `ORACLE_SCHEMA` | Schema the assistant may read | No |
| `VECTOR_DB_PATH` | Local Chroma location | No |
| `MCP_TRANSPORT` | `stdio` or `streamable-http` | No |
| `APP_ENV` | `development` / `staging` / `production` | No |
| `LOG_LEVEL` | `DEBUG`…`CRITICAL` | No |

Full list with comments: [`.env.example`](.env.example).

> ⚠️ **Never commit `.env`.** It is in `.gitignore`. Only `.env.example`
> (with empty values) belongs in Git.

---

## No Oracle? Use these options

1. **Oracle Free in Docker** (simplest for learning):
   ```powershell
   docker run -d --name oracle-free -p 1521:1521 `
     -e ORACLE_PASSWORD=Oracle123 `
     gvenzl/oracle-free:23-slim
   ```
   Wait ~1–2 minutes, then set `ORACLE_DSN=localhost:1521/FREEPDB1`.
   Phase 10 will add a `docker-compose.yml` that automates this.

2. **Oracle Live SQL** (browser only, no install) — good for exploring the
   `HR` sample schema, though the app itself needs a network-reachable DB.

3. **Oracle Autonomous Database** free tier (cloud) — download the wallet and
   point `ORACLE_DSN` at the TNS alias.

The app in Phase 1 runs fine with **no Oracle at all** — it only warns.

---

## Security notes

- Use a **read-only** Oracle user. Setup SQL is documented in `.env.example`.
- The MCP server is the *only* component that holds Oracle credentials.
- `execute_readonly_sql` is validated to allow `SELECT` only; `INSERT`,
  `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `MERGE`, `GRANT`,
  `REVOKE`, and PL/SQL blocks are rejected (implemented in Phase 4).
- Logs are redacted: passwords, API keys, and connection strings are masked
  before they are written. See `app/logging_config.py`.

---

## Build roadmap

| Phase | Contents | Status |
|---|---|---|
| 1 | Project structure, config, schemas, logging, API skeleton, VS Code, tests | ✅ |
| 2 | Document ingestion: load, clean, chunk, embed, store | ⏳ |
| 3 | Retrieval: vector search, reranking, citations | ⏳ |
| 4 | Oracle MCP server: connection, 5 tools, SQL security | ⏳ |
| 5 | MCP client | ⏳ |
| 6 | LangGraph agent: state, classify, route, reason | ⏳ |
| 7 | Combine RAG + MCP + LLM; real `/api/ask` | ⏳ |
| 8 | Streamlit UI | ⏳ |
| 9 | Full test suite (unit + integration, mocked Oracle) | ⏳ |
| 10 | Docker Compose, documentation, polish | ⏳ |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'app'`**
Run commands from the project root (`enterprise-ai-assistant/`), and make sure
the virtual environment is active. `pip install -e .` also fixes this.

**`python` opens the Microsoft Store**
Use the `py` launcher instead: `py -m venv .venv`, `py -m pytest`.

**Execution policy blocks venv activation**
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**Port 8000 already in use**
`uvicorn app.main:app --reload --port 8001`
