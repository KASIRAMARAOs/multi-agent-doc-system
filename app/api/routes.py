import os
import uuid
import logging
import time
from typing import Optional, List
from pathlib import Path

import aiofiles
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, Request
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_db
from app.db.models import (
    Document, DocumentStatus, AgentResult, AgentType,
    AgentStatus, QAInteraction
)
from app.schemas.document import (
    DocumentUploadResponse, DocumentDetailResponse, DocumentListResponse,
    QuestionRequest, QuestionResponse, AsyncQuestionResponse,
    QAInteractionResponse, HealthResponse, ProcessingStatsResponse,
    AgentResultResponse,
)
from app.tasks.document import process_document, answer_question_async
from app.agents.orchestrator import AgentOrchestrator

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter()

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx", "doc", "md", "markdown", "text", "rst", "log"}
MAX_FILE_SIZE = settings.MAX_FILE_SIZE_MB * 1024 * 1024


def get_file_extension(filename: str) -> str:
    return Path(filename).suffix.lstrip(".").lower()


# ── UPLOAD & PROCESS ───────────────────────────────────────────────────────────

@router.post("/documents/upload", response_model=DocumentUploadResponse, status_code=202, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    tags: Optional[str] = Query(default=None, description="Comma-separated tags"),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a document (PDF, DOCX, TXT) for async AI processing.
    Returns immediately with a document ID. Poll /documents/{id} for status.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = get_file_extension(file.filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    # Read file content
    file_bytes = await file.read()
    file_size = len(file_bytes)

    if file_size == 0:
        raise HTTPException(status_code=400, detail="File is empty")
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {file_size / 1024 / 1024:.1f}MB. Max: {settings.MAX_FILE_SIZE_MB}MB"
        )

    # Save to disk
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = f"{uuid.uuid4()}.{ext}"
    file_path = upload_dir / safe_filename

    async with aiofiles.open(file_path, "wb") as f:
        await f.write(file_bytes)

    # Parse tags
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    # Create document record
    doc = Document(
        filename=safe_filename,
        original_filename=file.filename,
        file_type=ext,
        file_size_bytes=file_size,
        file_path=str(file_path),
        status=DocumentStatus.UPLOADED,
        tags=tag_list,
    )
    db.add(doc)
    await db.flush()

    # Queue async processing
    task = process_document.apply_async(
        kwargs={"document_id": str(doc.id)},
        queue="documents",
    )

    doc.celery_task_id = task.id
    await db.commit()
    await db.refresh(doc)

    logger.info(f"Document uploaded: {file.filename} → {doc.id} | task:{task.id}")

    return DocumentUploadResponse(
        id=doc.id,
        filename=doc.filename,
        original_filename=doc.original_filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        status=doc.status,
        celery_task_id=doc.celery_task_id,
        created_at=doc.created_at,
        message="Document uploaded. AI processing started asynchronously. Poll /documents/{id} for results.",
    )


# ── DOCUMENT RETRIEVAL ─────────────────────────────────────────────────────────

@router.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: Optional[DocumentStatus] = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    """List all uploaded documents with their processing status."""
    filters = []
    if status:
        filters.append(Document.status == status)

    from sqlalchemy import and_, desc
    where = and_(*filters) if filters else True

    total = (await db.execute(select(func.count(Document.id)).where(where))).scalar()
    offset = (page - 1) * page_size

    result = await db.execute(
        select(Document).where(where)
        .order_by(desc(Document.created_at))
        .offset(offset).limit(page_size)
    )
    docs = result.scalars().all()

    doc_responses = []
    for doc in docs:
        ar_result = await db.execute(
            select(AgentResult).where(AgentResult.document_id == doc.id)
        )
        agent_results = ar_result.scalars().all()
        doc_responses.append(DocumentDetailResponse(
            id=doc.id, filename=doc.filename, original_filename=doc.original_filename,
            file_type=doc.file_type, file_size_bytes=doc.file_size_bytes,
            status=doc.status, text_length=doc.text_length or 0,
            page_count=doc.page_count or 0, word_count=doc.word_count or 0,
            chunk_count=doc.chunk_count or 0, error_message=doc.error_message,
            created_at=doc.created_at, processing_started_at=doc.processing_started_at,
            processing_completed_at=doc.processing_completed_at,
            processing_duration_seconds=doc.processing_duration_seconds,
            tags=doc.tags or [],
            agent_results=[AgentResultResponse.model_validate(ar) for ar in agent_results],
        ))

    return DocumentListResponse(
        documents=doc_responses, total=total, page=page,
        page_size=page_size, pages=max(1, (total + page_size - 1) // page_size)
    )


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse, tags=["Documents"])
async def get_document(document_id: str, db: AsyncSession = Depends(get_db)):
    """Get document details and all agent results."""
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    ar_result = await db.execute(
        select(AgentResult).where(AgentResult.document_id == doc.id)
    )
    agent_results = ar_result.scalars().all()

    return DocumentDetailResponse(
        id=doc.id, filename=doc.filename, original_filename=doc.original_filename,
        file_type=doc.file_type, file_size_bytes=doc.file_size_bytes,
        status=doc.status, text_length=doc.text_length or 0,
        page_count=doc.page_count or 0, word_count=doc.word_count or 0,
        chunk_count=doc.chunk_count or 0, error_message=doc.error_message,
        created_at=doc.created_at, processing_started_at=doc.processing_started_at,
        processing_completed_at=doc.processing_completed_at,
        processing_duration_seconds=doc.processing_duration_seconds,
        tags=doc.tags or [],
        agent_results=[AgentResultResponse.model_validate(ar) for ar in agent_results],
    )


@router.get("/documents/{document_id}/results/{agent_type}", response_model=AgentResultResponse, tags=["Results"])
async def get_agent_result(document_id: str, agent_type: AgentType, db: AsyncSession = Depends(get_db)):
    """Get a specific agent's result for a document."""
    result = await db.execute(
        select(AgentResult).where(
            AgentResult.document_id == document_id,
            AgentResult.agent_type == agent_type
        )
    )
    ar = result.scalar_one_or_none()
    if not ar:
        raise HTTPException(status_code=404, detail=f"No {agent_type.value} result found for this document")
    return AgentResultResponse.model_validate(ar)


# ── Q&A ────────────────────────────────────────────────────────────────────────

@router.post("/documents/{document_id}/ask", response_model=QuestionResponse, tags=["Q&A"])
async def ask_question_sync(
    document_id: str,
    body: QuestionRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Synchronously answer a question about a document using the Q&A agent.
    Best for interactive use. Blocks until answer is ready (~2-5s).
    """
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if doc.status != DocumentStatus.COMPLETED:
        raise HTTPException(
            status_code=409,
            detail=f"Document is not ready. Status: {doc.status.value}"
        )
    if not doc.raw_text:
        raise HTTPException(status_code=422, detail="Document has no extracted text")

    start = time.time()
    orchestrator = AgentOrchestrator()
    qa_result = orchestrator.answer_question(doc.raw_text, body.question)
    duration = round(time.time() - start, 3)

    output = qa_result.get("output") or {}

    # Store interaction
    interaction = QAInteraction(
        document_id=doc.id,
        question=body.question,
        answer=output.get("answer"),
        confidence=output.get("confidence"),
        sources=output.get("source_quotes", []),
        tokens_used=qa_result.get("tokens_used", 0),
        cost_usd=qa_result.get("cost_usd", 0.0),
        duration_seconds=duration,
    )
    db.add(interaction)
    await db.commit()

    return QuestionResponse(
        question=body.question,
        answer=output.get("answer"),
        confidence=output.get("confidence"),
        source_quotes=output.get("source_quotes", []),
        is_answerable=output.get("is_answerable", True),
        unanswerable_reason=output.get("unanswerable_reason"),
        tokens_used=qa_result.get("tokens_used", 0),
        cost_usd=qa_result.get("cost_usd", 0.0),
        duration_seconds=duration,
    )


@router.post("/documents/{document_id}/ask-async", response_model=AsyncQuestionResponse, status_code=202, tags=["Q&A"])
async def ask_question_async(
    document_id: str,
    body: QuestionRequest,
    db: AsyncSession = Depends(get_db),
):
    """Submit a question for async processing. Poll /tasks/{task_id} for the answer."""
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if doc.status != DocumentStatus.COMPLETED:
        raise HTTPException(status_code=409, detail=f"Document not ready. Status: {doc.status.value}")

    task = answer_question_async.apply_async(
        kwargs={"document_id": document_id, "question": body.question},
        queue="documents",
    )

    return AsyncQuestionResponse(
        task_id=task.id,
        document_id=doc.id,
        question=body.question,
    )


@router.get("/documents/{document_id}/qa-history", response_model=List[QAInteractionResponse], tags=["Q&A"])
async def get_qa_history(document_id: str, db: AsyncSession = Depends(get_db)):
    """Get all Q&A interactions for a document."""
    from sqlalchemy import desc
    result = await db.execute(
        select(QAInteraction)
        .where(QAInteraction.document_id == document_id)
        .order_by(desc(QAInteraction.created_at))
    )
    interactions = result.scalars().all()
    return [QAInteractionResponse.model_validate(i) for i in interactions]


# ── TASK STATUS ────────────────────────────────────────────────────────────────

@router.get("/tasks/{task_id}", tags=["Tasks"])
async def get_task_status(task_id: str):
    """Poll Celery task status and result."""
    from app.core.celery_app import celery_app
    result = celery_app.AsyncResult(task_id)
    return {
        "task_id": task_id,
        "status": result.status,
        "result": result.result if result.ready() else None,
        "ready": result.ready(),
        "successful": result.successful() if result.ready() else None,
    }


# ── SYSTEM ─────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health(db: AsyncSession = Depends(get_db)):
    db_status = "ok"
    redis_status = "ok"
    celery_workers = 0
    try:
        await db.execute("SELECT 1")
    except Exception:
        db_status = "error"
    try:
        import redis
        r = redis.from_url(settings.REDIS_URL)
        r.ping()
        from app.core.celery_app import celery_app
        inspect = celery_app.control.inspect(timeout=1.0)
        active = inspect.active()
        celery_workers = len(active) if active else 0
    except Exception:
        redis_status = "error"
    status = "healthy" if db_status == "ok" and redis_status == "ok" else "degraded"
    return HealthResponse(status=status, database=db_status, redis=redis_status, celery_workers=celery_workers)


@router.get("/stats", response_model=ProcessingStatsResponse, tags=["System"])
async def get_stats(db: AsyncSession = Depends(get_db)):
    """Get processing statistics."""
    total = (await db.execute(select(func.count(Document.id)))).scalar()
    processing = (await db.execute(
        select(func.count(Document.id)).where(Document.status == DocumentStatus.PROCESSING)
    )).scalar()
    completed = (await db.execute(
        select(func.count(Document.id)).where(Document.status == DocumentStatus.COMPLETED)
    )).scalar()
    failed = (await db.execute(
        select(func.count(Document.id)).where(Document.status == DocumentStatus.FAILED)
    )).scalar()
    total_tokens = (await db.execute(select(func.sum(AgentResult.tokens_used)))).scalar() or 0
    total_cost = (await db.execute(select(func.sum(AgentResult.cost_usd)))).scalar() or 0.0
    avg_duration = (await db.execute(
        select(func.avg(Document.processing_duration_seconds))
        .where(Document.status == DocumentStatus.COMPLETED)
    )).scalar()
    return ProcessingStatsResponse(
        total_documents=total, processing_documents=processing,
        completed_documents=completed, failed_documents=failed,
        total_tokens_used=total_tokens, total_cost_usd=round(total_cost, 6),
        avg_processing_seconds=round(avg_duration, 2) if avg_duration else None,
    )
