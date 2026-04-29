# Agentic AI Enterprise Operations Platform

An LLM-powered multi-agent platform that automates enterprise workflows — ticket resolution, data retrieval, approval routing, and knowledge management — using autonomous AI agents with function-calling, prompt chaining, and shared memory.

Built on **Google Gemini** for LLM intelligence and **BigQuery** for persistent analytics-grade storage.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        FastAPI Application                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │
│  │ REST API │  │WebSocket │  │  Health   │  │   Swagger UI   │  │
│  │ /api/v1  │  │   /ws    │  │ /health  │  │    /docs       │  │
│  └────┬─────┘  └────┬─────┘  └──────────┘  └────────────────┘  │
│       │              │                                           │
│  ┌────▼──────────────▼──────────────────────────────────────┐   │
│  │                   ORCHESTRATOR                            │   │
│  │  • Task Decomposition (Gemini-powered)                   │   │
│  │  • Dynamic Agent Routing                                  │   │
│  │  • Parallel Execution with Semaphore Control              │   │
│  │  • Result Synthesis                                       │   │
│  └────┬──────────┬──────────┬──────────┬────────────────────┘   │
│       │          │          │          │                         │
│  ┌────▼───┐ ┌───▼────┐ ┌──▼─────┐ ┌──▼──────┐                 │
│  │ Ticket │ │  Data  │ │Approval│ │Knowledge│  ◄─ Agents       │
│  │ Agent  │ │Retrieval│ │ Agent  │ │  Agent  │                  │
│  └────┬───┘ └───┬────┘ └──┬─────┘ └──┬──────┘                  │
│       │         │         │          │                           │
│  ┌────▼─────────▼─────────▼──────────▼──────────────────────┐   │
│  │                    CORE ENGINE                            │   │
│  │  ┌─────────┐  ┌──────────┐  ┌───────┐  ┌─────────────┐  │   │
│  │  │ Gemini  │  │  Memory  │  │ Tools │  │   Prompt    │  │   │
│  │  │ Client  │  │  Store   │  │Registry│  │   Chain     │  │   │
│  │  └─────────┘  └──────────┘  └───────┘  └─────────────┘  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                 DATA LAYER (BigQuery)                      │   │
│  │  Tickets │ AgentTasks │ Approvals │ Knowledge │ Workflows │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

**Key Design Patterns:**
- **Plan → Execute → Reflect** lifecycle for every agent
- **Multi-agent orchestration** with parallel execution groups and dependency resolution
- **Gemini function-calling loop**: LLM decides which tools to invoke, engine executes, results feed back
- **Memory-based context sharing**: agents on the same task share findings through a centralized memory store
- **Prompt chaining**: multi-step LLM reasoning with conditional branching and data transforms

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Framework** | FastAPI (async) + Uvicorn |
| **LLM** | Google Gemini 2.0 Flash (via `google-generativeai` SDK) |
| **Database** | Google BigQuery (prod) / In-memory dict store (dev) |
| **Memory** | In-memory store (dev) / Redis (prod) |
| **Deploy** | GCP Cloud Run (source deploy via Buildpacks — no Docker) |
| **Infra** | Terraform (BigQuery, Redis, Secret Manager, IAM) |
| **CI/CD** | Google Cloud Build |
| **Testing** | pytest + pytest-asyncio (212 tests, 100% coverage) |

---

## Prerequisites

- **Python 3.11+**
- **Google Gemini API key** ([Get one here](https://aistudio.google.com/apikey))
- **gcloud CLI** (for deployment only)
- **Terraform 1.5+** (for infrastructure provisioning, optional)

No Docker required. Locally the app uses an in-memory data store — no BigQuery credentials needed for development. In production, BigQuery tables are auto-created on first startup.

---

## Quick Start (Local Development)

### 1. Clone & Setup

```bash
git clone https://github.com/your-org/agentic-ai-platform.git
cd agentic-ai-platform

# One-command setup: creates virtualenv + installs deps
chmod +x scripts/dev.sh
./scripts/dev.sh --setup
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set your Gemini API key:
#   GOOGLE_API_KEY=your-gemini-api-key
```

### 3. Run the Server

```bash
# Option A: Dev script (auto-creates .env, handles venv)
./scripts/dev.sh

# Option B: Seed sample data first, then start
./scripts/dev.sh --seed

# Option C: Direct uvicorn
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API is now live at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health**: http://localhost:8000/health

### How the Data Store Works

Locally (when `GCP_PROJECT_ID` is not set), the app uses a fast in-memory dict store that mirrors the BigQuery API. No GCP credentials needed. In production, it auto-detects BigQuery and creates the dataset + tables on first startup.

---

## Running Tests

```bash
# Via dev script
./scripts/dev.sh --test

# Or directly
source .venv/bin/activate
pytest tests/ -v

# With coverage
pytest tests/ --cov=app --cov-report=term-missing
```

**212 tests, 100% code coverage.** Tests use the in-memory store and mock Gemini — no API keys or GCP credentials needed.

---

## API Usage Examples

### Submit a Task to the Orchestrator (Async)

```bash
curl -X POST http://localhost:8000/api/v1/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "instruction": "Resolve the production database timeout issue, check for similar past incidents, and notify the SRE team",
    "context": {"environment": "production", "service": "api-gateway"},
    "priority": "critical"
  }'
```

### Submit a Task (Synchronous)

```bash
curl -X POST http://localhost:8000/api/v1/tasks/sync \
  -H "Content-Type: application/json" \
  -d '{"instruction": "Search the knowledge base for VPN troubleshooting guides"}'
```

### Create a Ticket

```bash
curl -X POST http://localhost:8000/api/v1/tickets \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Production API returning 504 errors",
    "description": "Users report intermittent timeouts on /api/orders since 2pm EST",
    "priority": "critical",
    "category": "infrastructure"
  }'
```

### AI-Resolve a Ticket

```bash
curl -X POST http://localhost:8000/api/v1/tickets/{ticket_id}/resolve
```

### WebSocket (Real-time Updates)

```javascript
const ws = new WebSocket('ws://localhost:8000/ws');
ws.onmessage = (e) => console.log(JSON.parse(e.data));
ws.send(JSON.stringify({ type: 'subscribe', task_id: 'abc-123' }));
```

---

## Project Structure

```
agentic-ai-platform/
├── app/
│   ├── main.py                  # FastAPI entry point, routers, middleware
│   ├── config.py                # Pydantic settings (Gemini + BigQuery config)
│   ├── core/
│   │   ├── llm.py               # Gemini client with function-calling loop
│   │   ├── memory.py            # Memory store (context sharing between agents)
│   │   ├── tools.py             # Tool registry + 8 built-in enterprise tools
│   │   └── prompt_chain.py      # Multi-step prompt chaining engine
│   ├── agents/
│   │   ├── base.py              # Base agent (plan→execute→reflect lifecycle)
│   │   ├── orchestrator.py      # Multi-agent orchestrator (task decomposition)
│   │   ├── ticket_agent.py      # Ticket triage & resolution
│   │   ├── data_retrieval_agent.py  # Data query & summarization
│   │   ├── approval_agent.py    # Approval routing & policy checks
│   │   └── knowledge_agent.py   # Knowledge search & curation
│   ├── models/
│   │   ├── database.py          # BigQuery client + in-memory fallback
│   │   ├── entities.py          # Table names, enums, row factories
│   │   └── schemas.py           # Pydantic request/response schemas
│   ├── services/
│   │   ├── ticket_service.py    # Ticket CRUD
│   │   ├── approval_service.py  # Approval CRUD + decisions
│   │   └── knowledge_service.py # Knowledge article CRUD + search
│   └── api/
│       ├── routes/              # REST API endpoints
│       └── websocket.py         # Real-time WebSocket handler
├── tests/                       # 212 tests, 100% coverage
├── scripts/
│   ├── dev.sh                   # Local dev runner (setup/run/test/lint)
│   ├── deploy.sh                # One-command GCP deploy from source
│   └── seed_data.py             # Sample data seeder
├── terraform/                   # GCP infra (BigQuery, Redis, Secret Manager, IAM)
├── Procfile                     # Buildpacks entry point
├── runtime.txt                  # Python version for Buildpacks
├── cloudbuild.yaml              # CI/CD pipeline
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gcloudignore
└── .gitignore
```

---

## Deploying to GCP

### Option A: One-Command Source Deploy

```bash
chmod +x scripts/deploy.sh

# Store your Gemini API key in Secret Manager
echo -n 'your-gemini-key' | gcloud secrets create agentic-ai-platform-gemini-key --data-file=-

# Deploy (builds from source, no Docker needed)
./scripts/deploy.sh YOUR_GCP_PROJECT_ID us-central1
```

### Option B: Terraform + Source Deploy

```bash
cd terraform

cat > terraform.tfvars <<EOF
project_id     = "your-gcp-project-id"
google_api_key = "your-gemini-api-key"
EOF

terraform init && terraform apply

# Terraform outputs the exact deploy command
terraform output deploy_command
```

**Resources provisioned by Terraform:** BigQuery dataset, Memorystore Redis, Secret Manager secret, VPC connector, IAM service account with least-privilege roles.

### Option C: Cloud Build CI/CD

```bash
gcloud builds triggers create github \
  --repo-name=agentic-ai-platform \
  --repo-owner=your-org \
  --branch-pattern='^main$' \
  --build-config=cloudbuild.yaml
```

Every push to `main`: run tests → deploy from source to Cloud Run.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | Yes | — | Google Gemini API key |
| `GCP_PROJECT_ID` | For BigQuery | — | GCP project (in-memory store used if unset) |
| `BQ_DATASET` | No | `agentic_platform` | BigQuery dataset name |
| `BQ_LOCATION` | No | `US` | BigQuery dataset location |
| `GEMINI_MODEL` | No | `gemini-2.0-flash` | Gemini model name |
| `APP_ENV` | No | `development` | Environment |
| `APP_PORT` | No | `8000` | Server port |
| `REDIS_URL` | No | `redis://localhost:6379/0` | Redis URL |
| `LLM_TEMPERATURE` | No | `0.1` | LLM temperature |
| `AGENT_MAX_ITERATIONS` | No | `10` | Max tool-calling iterations |
| `ORCHESTRATOR_MAX_CONCURRENT_AGENTS` | No | `5` | Max parallel agents |

---

## Dev Script Reference

```bash
./scripts/dev.sh              # Start dev server with auto-reload
./scripts/dev.sh --setup      # Create virtualenv + install dependencies
./scripts/dev.sh --seed       # Seed sample data + start server
./scripts/dev.sh --test       # Run tests with coverage
./scripts/dev.sh --lint       # Run ruff + black checks
```

---

## License

MIT
