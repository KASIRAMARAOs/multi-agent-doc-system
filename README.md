# 🤖 Multi-Agent AI Document Processing System

A production-grade distributed AI pipeline that processes documents using multiple specialized agents (Summarizer, Q&A, Insights) with asynchronous execution, parallel processing, and scalable backend architecture.

---

## 💡 Key Highlights

* 🧠 Designed a modular multi-agent AI architecture
* ⚡ Asynchronous processing using Celery + Redis
* 🔄 Parallel execution of AI agents for performance optimization
* 📊 Advanced document analysis (sentiment, risks, insights, entities)
* 💰 Token usage tracking with cost estimation
* 🏗 Built as a production-style distributed backend system

---

## 🚀 Features

* **Multi-Agent Pipeline** — Summarizer → Q&A + Insights
* **Async Processing** — Immediate response with background execution
* **Parallel Agent Execution** — Improves throughput and latency
* **Multi-format Support** — PDF, DOCX, TXT, Markdown, RST
* **Real-time Q&A** — Query processed documents
* **Deep Insights Engine** — sentiment, risks, opportunities, actions
* **Token & Cost Tracking** — per-request usage
* **Scalable Architecture** — queue-based distributed processing
* **Monitoring Dashboard** — Celery Flower integration

---

## 🛠 Tech Stack

| Layer            | Technology                    |
| ---------------- | ----------------------------- |
| Backend API      | FastAPI, Uvicorn              |
| AI               | OpenAI GPT (configurable)     |
| Task Queue       | Celery                        |
| Broker           | Redis                         |
| Database         | PostgreSQL (SQLAlchemy async) |
| Document Parsing | pypdf, python-docx            |
| DevOps           | Docker, Docker Compose        |

---

## 🧠 System Architecture

```id="arch1"
Client → FastAPI → Celery Queue → Worker Pool → AI Agents → PostgreSQL
```

### 🔄 Flow Overview

1. Client uploads document
2. FastAPI validates and stores metadata
3. Celery task is triggered
4. Worker parses document → extracts text
5. Summarizer agent runs first
6. Q&A and Insights agents run in parallel
7. Results are aggregated and stored
8. Client retrieves processed output

---

## 🔄 Multi-Agent Processing Pipeline

```id="pipeline"
┌─────────────────────────────────────────────┐
│              Document Upload                │
└──────────────────────┬──────────────────────┘
                       │
                       ▼
              ┌──────────────────┐
              │  Celery Worker   │
              │  (Parse Stage)   │
              └─────────┬────────┘
                        │
                        ▼
              ┌──────────────────┐
              │  Summarizer      │
              │  Agent           │
              └─────────┬────────┘
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
┌──────────────┐              ┌──────────────────┐
│  Q&A Agent   │              │  Insights Agent  │
│              │              │                  │
│ Generate Q&A │              │ Risks, sentiment │
│ Answer queries│             │ entities, actions│
└──────┬───────┘              └────────┬─────────┘
       │                              │
       └──────────────┬───────────────┘
                      ▼
           ┌──────────────────────┐
           │ PostgreSQL Database  │
           │ (Results storage)    │
           └──────────────────────┘
```

---

## 🧠 Agent Responsibilities

### 🧾 Summarizer Agent

* Executive summary
* Key points extraction
* Topic classification
* Reading time estimation
* Tone & audience detection

---

### ❓ Q&A Agent

* Auto-generates Q&A pairs
* Answers user queries dynamically
* Confidence scoring
* Source quote extraction

---

### 📊 Insights Agent

* Sentiment analysis (-1 to +1 score)
* Risk detection with severity levels
* Opportunity identification
* Actionable recommendations
* Named entity extraction
* Critical evaluation (strengths, gaps)

---

## ⚙️ Setup Instructions

### 🔧 Prerequisites

* Docker & Docker Compose
* OpenAI API key

---

### 🚀 Quick Start (Docker)

```bash id="setup1"
git clone https://github.com/KASIRAMARAOs/multi-agent-doc-system.git
cd multi-agent-doc-system

export OPENAI_API_KEY=your_api_key

docker-compose up --build
```

---

### 💻 Local Development

```bash id="setup2"
docker-compose up db redis -d

pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000

celery -A app.core.celery_app worker \
  --loglevel=info --queues=documents --concurrency=2
```

---

## 🔌 API Endpoints

### Document APIs

```id="api1"
POST   /api/v1/documents/upload
GET    /api/v1/documents
GET    /api/v1/documents/{id}
GET    /api/v1/documents/{id}/results/{agent}
```

---

### Q&A APIs

```id="api2"
POST   /api/v1/documents/{id}/ask
POST   /api/v1/documents/{id}/ask-async
GET    /api/v1/documents/{id}/qa-history
```

---

### Task & Health

```id="api3"
GET    /api/v1/tasks/{task_id}
GET    /api/v1/health
GET    /api/v1/stats
```

---

## 🔄 Asynchronous Processing Model

* API responds immediately after upload
* Tasks are processed via Celery workers
* Results are stored asynchronously
* Client polls or fetches results

---

## 💰 Cost Estimation

* Avg document (5 pages): ~$0.003–0.01
* Per Q&A query: ~$0.001

---

## 📈 Scalability Considerations

* Horizontal scaling using multiple Celery workers
* Redis-based queue for load distribution
* Parallel agent execution reduces latency
* Stateless API layer enables scaling

---

## 📌 Future Improvements

* Web dashboard for visualization
* Streaming AI responses
* Multi-model support
* Advanced orchestration strategies

---

## 👨‍💻 Author

**Kasi Sripalasetty**
