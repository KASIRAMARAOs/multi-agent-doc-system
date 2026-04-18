# Multi-Agent AI Document System

A production-grade multi-agent AI pipeline that processes documents through three specialized agents — Summarizer, Q&A, and Insights — powered by OpenAI and orchestrated via Celery.

## Features

- **3 Specialized AI Agents** running in a coordinated pipeline
- **Async Processing** — upload returns immediately, agents run in background via Celery
- **Multi-format Support** — PDF, DOCX, TXT, Markdown, RST
- **Real-time Q&A** — ask any question about a processed document (sync + async)
- **Deep Analytics** — entities, sentiment, risks, opportunities, recommendations
- **Token & Cost Tracking** — per-agent usage and USD cost estimation
- **Parallel Agent Execution** — Q&A and Insights agents run simultaneously
- **Flower Dashboard** — live Celery worker monitoring

## Tech Stack

| Component | Technology |
|---|---|
| API | Python 3.11, FastAPI, Uvicorn |
| AI | OpenAI GPT-4o-mini (configurable) |
| Task Queue | Celery 5 |
| Broker/Backend | Redis |
| Database | PostgreSQL 15, SQLAlchemy 2 (async) |
| Doc Parsing | pypdf, python-docx, chardet |
| Containerization | Docker, Docker Compose |

## Agent Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                    Document Upload                       │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
                  ┌───────────────┐
                  │  Celery Task  │  Phase 1: Parse
                  │  (parse file) │  PDF/DOCX/TXT → raw text
                  └───────┬───────┘
                          │
                          ▼
                  ┌───────────────┐
                  │  Summarizer   │  Phase 2: Always runs first
                  │    Agent      │  → executive summary, key points,
                  └───────┬───────┘    topics, tone, reading time
                          │
              ┌───────────┴───────────┐
              │   (parallel threads)  │
              ▼                       ▼
      ┌──────────────┐      ┌──────────────────┐
      │   Q&A Agent  │      │  Insights Agent  │
      │              │      │                  │
      │ Auto Q&A     │      │ Entities, risks, │
      │ pairs from   │      │ opportunities,   │
      │ document     │      │ sentiment, action│
      └──────┬───────┘      └────────┬─────────┘
             │                       │
             └───────────┬───────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │  Results stored in  │
              │    PostgreSQL       │
              └─────────────────────┘
```

### Agent Details

#### Agent 1: Summarizer
- Executive summary (2-3 sentences)
- 5-10 key points
- Main topics/themes
- Document type detection
- Estimated reading time
- Tone and target audience analysis

#### Agent 2: Q&A
- Auto-generates 8 Q&A pairs covering key information
- Answers user-provided questions in real-time
- Confidence scoring per answer
- Source quote extraction

#### Agent 3: Insights
- Key insights with importance ranking (high/medium/low)
- Sentiment analysis (-1.0 to +1.0 score)
- Action items and recommendations
- Risk assessment with severity and mitigation
- Opportunities identification
- Named entity extraction (people, orgs, locations, dates, numbers, technologies)
- Critical evaluation (strengths, weaknesses, gaps)

## Setup

### Prerequisites
- Docker & Docker Compose
- OpenAI API key

### Quick Start

```bash
git clone <repo>
cd project4-ai-document-system

# Set your OpenAI key
export OPENAI_API_KEY=sk-your-key-here

# Start all services
docker-compose up --build

# API:    http://localhost:8000
# Docs:   http://localhost:8000/docs
# Flower: http://localhost:5555 (admin:admin)
```

### Local Development

```bash
docker-compose up db redis -d

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set OPENAI_API_KEY, use localhost for DB/Redis

# Run API
uvicorn app.main:app --reload --port 8000

# Run Celery worker (new terminal)
celery -A app.core.celery_app.celery_app worker \
  --loglevel=info --queues=documents --concurrency=2
```

## API Reference

```
POST  /api/v1/documents/upload              Upload document for processing
GET   /api/v1/documents                     List all documents
GET   /api/v1/documents/{id}                Get document + all agent results
GET   /api/v1/documents/{id}/results/{agent} Get specific agent result
                                             agent: summarizer | qa | insights

POST  /api/v1/documents/{id}/ask            Ask question (sync, ~3-5s)
POST  /api/v1/documents/{id}/ask-async      Ask question (async, returns task_id)
GET   /api/v1/documents/{id}/qa-history     All Q&A interactions for document

GET   /api/v1/tasks/{task_id}               Poll Celery task status

GET   /api/v1/health                        Health check
GET   /api/v1/stats                         Processing statistics
```

### Upload a Document

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@report.pdf" \
  -F "tags=quarterly,finance"

# Response (202):
# {
#   "id": "uuid",
#   "status": "uploaded",
#   "celery_task_id": "...",
#   "message": "Document uploaded. AI processing started..."
# }
```

### Poll for Results

```bash
# Poll until status = "completed"
curl http://localhost:8000/api/v1/documents/{id}

# Get just the summary
curl http://localhost:8000/api/v1/documents/{id}/results/summarizer

# Get insights
curl http://localhost:8000/api/v1/documents/{id}/results/insights
```

### Ask a Question

```bash
curl -X POST http://localhost:8000/api/v1/documents/{id}/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main risks identified in this document?"}'

# Response:
# {
#   "answer": "The document identifies three main risks...",
#   "confidence": 0.92,
#   "source_quotes": ["relevant quote from document"],
#   "is_answerable": true
# }
```

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI API key (**required**) | — |
| `OPENAI_MODEL` | Model to use | `gpt-4o-mini` |
| `OPENAI_MAX_TOKENS` | Max tokens per agent call | `2000` |
| `DATABASE_URL` | Async PostgreSQL DSN | — |
| `CELERY_BROKER_URL` | Redis broker | — |
| `MAX_FILE_SIZE_MB` | Max upload size | `20` |
| `CHUNK_SIZE` | Text chunk size for LLM | `3000` |

## Cost Estimation

With `gpt-4o-mini` (~$0.00015/1K input tokens):
- Average document (5 pages): ~$0.003–0.01 per full pipeline run
- Q&A question: ~$0.001 per question
