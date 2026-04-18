from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
import time
import logging
import os

from app.api.routes import router
from app.core.config import get_settings
from app.db.session import create_tables

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Multi-Agent AI Document System...")
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    await create_tables()
    logger.info("Database tables ready")
    logger.info(f"Upload directory: {settings.UPLOAD_DIR}")
    logger.info(f"OpenAI model: {settings.OPENAI_MODEL}")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Multi-Agent AI Document System",
    description="""
## Multi-Agent AI Document Processing System

Upload documents (PDF, DOCX, TXT) and have them processed by a pipeline of specialized AI agents:

### Agents
| Agent | Role |
|---|---|
| **Summarizer** | Executive summary, key points, topics, tone, reading time |
| **Q&A** | Auto-generates question-answer pairs + answers user questions |
| **Insights** | Deep insights, sentiment, entities, risks, opportunities, recommendations |

### Processing Flow
```
Upload → Parse (Celery) → SummarizerAgent → QA + Insights (parallel) → Results stored
```

### Features
- Async processing via Celery workers
- Real-time Q&A against any processed document
- Full token usage and cost tracking per agent
- Supports PDF, DOCX, TXT, Markdown
- Paginated document history with agent results
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = (time.time() - start) * 1000
    response.headers["X-Process-Time"] = f"{elapsed:.2f}ms"
    return response


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


app.include_router(router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    return """
<!DOCTYPE html>
<html>
<head>
  <title>AI Document System</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9;
           display: flex; align-items: center; justify-content: center;
           min-height: 100vh; padding: 20px; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 16px;
            padding: 48px; max-width: 680px; width: 100%; }
    h1 { color: #58a6ff; font-size: 28px; margin-bottom: 8px; }
    .subtitle { color: #8b949e; margin-bottom: 32px; }
    .agents { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 24px 0; }
    .agent { background: #0d1117; border: 1px solid #30363d; border-radius: 10px;
             padding: 16px; text-align: center; }
    .agent-icon { font-size: 28px; margin-bottom: 8px; }
    .agent-name { color: #58a6ff; font-weight: 600; font-size: 13px; margin-bottom: 4px; }
    .agent-desc { color: #8b949e; font-size: 11px; }
    .links { display: flex; gap: 12px; margin-top: 28px; flex-wrap: wrap; }
    .link { background: #21262d; border: 1px solid #30363d; color: #c9d1d9;
            text-decoration: none; padding: 10px 20px; border-radius: 8px;
            font-size: 13px; transition: border-color 0.2s; }
    .link:hover { border-color: #58a6ff; color: #58a6ff; }
    .link.primary { background: #1f6feb; border-color: #1f6feb; color: white; }
    .flow { background: #0d1117; border: 1px solid #30363d; border-radius: 10px;
            padding: 16px; margin: 20px 0; font-family: monospace; font-size: 12px;
            color: #8b949e; }
    .flow span { color: #58a6ff; }
  </style>
</head>
<body>
  <div class="card">
    <h1>🤖 AI Document System</h1>
    <p class="subtitle">Multi-agent document analysis powered by OpenAI</p>
    <div class="agents">
      <div class="agent">
        <div class="agent-icon">📋</div>
        <div class="agent-name">Summarizer</div>
        <div class="agent-desc">Key points, topics & executive summary</div>
      </div>
      <div class="agent">
        <div class="agent-icon">❓</div>
        <div class="agent-name">Q&amp;A Agent</div>
        <div class="agent-desc">Auto Q&amp;A pairs + question answering</div>
      </div>
      <div class="agent">
        <div class="agent-icon">💡</div>
        <div class="agent-name">Insights</div>
        <div class="agent-desc">Entities, sentiment & recommendations</div>
      </div>
    </div>
    <div class="flow">
      Upload → <span>Parse</span> → <span>Summarizer</span> → <span>Q&amp;A ∥ Insights</span> → Results
    </div>
    <div class="links">
      <a href="/docs" class="link primary">📚 API Docs</a>
      <a href="/api/v1/health" class="link">❤️ Health</a>
      <a href="/api/v1/stats" class="link">📊 Stats</a>
      <a href="/redoc" class="link">📖 ReDoc</a>
    </div>
  </div>
</body>
</html>
"""
