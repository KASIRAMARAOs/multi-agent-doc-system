"""
Celery tasks for async document processing.

Task flow:
1. process_document      — parse file, extract text, store in DB
2. run_agent_pipeline    — run all 3 agents, store results
3. run_single_agent      — run one specific agent
4. answer_document_question — real-time Q&A against a document
"""
import os
import logging
import traceback
from datetime import datetime
from typing import Optional
from uuid import UUID

from celery import Task as CeleryTask
from celery.utils.log import get_task_logger

from app.core.celery_app import celery_app
from app.core.config import get_settings
from app.db.models import Document, DocumentStatus, AgentResult as DBAgentResult, AgentType, AgentStatus, QAInteraction
from app.db.session import get_sync_db
from app.services.document_parser import parse_document, chunk_text
from app.agents.orchestrator import AgentOrchestrator

logger = get_task_logger(__name__)
settings = get_settings()


class DocumentTask(CeleryTask):
    abstract = True

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        doc_id = kwargs.get("document_id") or (args[0] if args else None)
        if doc_id:
            db = get_sync_db()
            try:
                doc = db.query(Document).filter(Document.id == doc_id).first()
                if doc:
                    doc.status = DocumentStatus.FAILED
                    doc.error_message = str(exc)
                    db.commit()
            except Exception:
                db.rollback()
            finally:
                db.close()


@celery_app.task(
    bind=True,
    base=DocumentTask,
    name="app.tasks.document.process_document",
    queue="documents",
    max_retries=2,
    default_retry_delay=30,
)
def process_document(self, document_id: str) -> dict:
    """
    Phase 1: Parse uploaded file and extract raw text.
    Updates document status and stores extracted text.
    """
    db = get_sync_db()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            raise ValueError(f"Document {document_id} not found")

        logger.info(f"Processing document: {doc.original_filename} ({doc.file_size_bytes} bytes)")

        doc.status = DocumentStatus.PROCESSING
        doc.processing_started_at = datetime.utcnow()
        doc.celery_task_id = self.request.id
        db.commit()

        # Read file bytes
        if not doc.file_path or not os.path.exists(doc.file_path):
            raise FileNotFoundError(f"File not found: {doc.file_path}")

        with open(doc.file_path, "rb") as f:
            file_bytes = f.read()

        # Parse document
        raw_text, page_count, word_count = parse_document(file_bytes, doc.file_type)

        if not raw_text.strip():
            raise ValueError("Document appears to be empty or unreadable")

        # Count chunks
        chunks = chunk_text(raw_text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

        doc.raw_text = raw_text
        doc.text_length = len(raw_text)
        doc.page_count = page_count
        doc.word_count = word_count
        doc.chunk_count = len(chunks)
        db.commit()

        logger.info(
            f"Document parsed: {doc.original_filename} | "
            f"{word_count} words | {page_count} pages | {len(chunks)} chunks"
        )

        # Immediately queue the agent pipeline
        run_agent_pipeline.apply_async(
            kwargs={"document_id": document_id},
            queue="documents",
        )

        return {
            "document_id": document_id,
            "text_length": len(raw_text),
            "word_count": word_count,
            "page_count": page_count,
            "chunk_count": len(chunks),
        }

    except Exception as exc:
        logger.error(f"process_document failed: {exc}\n{traceback.format_exc()}")
        db.rollback()
        try:
            doc = db.query(Document).filter(Document.id == document_id).first()
            if doc:
                doc.status = DocumentStatus.FAILED
                doc.error_message = str(exc)
                db.commit()
        except Exception:
            db.rollback()
        raise self.retry(exc=exc, countdown=30)
    finally:
        db.close()


@celery_app.task(
    bind=True,
    base=DocumentTask,
    name="app.tasks.document.run_agent_pipeline",
    queue="documents",
    max_retries=1,
    default_retry_delay=60,
)
def run_agent_pipeline(self, document_id: str) -> dict:
    """
    Phase 2: Run all 3 AI agents on the parsed document.
    Stores individual agent results in the database.
    """
    db = get_sync_db()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            raise ValueError(f"Document {document_id} not found")

        if not doc.raw_text:
            raise ValueError("Document has no extracted text. Run process_document first.")

        logger.info(f"Running agent pipeline for: {doc.original_filename}")

        # Create pending agent result records
        agent_records = {}
        for agent_type in [AgentType.SUMMARIZER, AgentType.QA, AgentType.INSIGHTS]:
            record = DBAgentResult(
                document_id=doc.id,
                agent_type=agent_type,
                status=AgentStatus.PENDING,
            )
            db.add(record)
            db.flush()
            agent_records[agent_type.value] = record

        db.commit()

        # Run orchestrator
        orchestrator = AgentOrchestrator(parallel=True)
        pipeline_result = orchestrator.run_all(
            document_text=doc.raw_text,
            filename=doc.original_filename,
        )

        # Map agent names to types
        name_to_type = {
            "summarizer": AgentType.SUMMARIZER,
            "qa": AgentType.QA,
            "insights": AgentType.INSIGHTS,
        }

        # Save each agent's result
        for agent_name, agent_data in pipeline_result["agents"].items():
            agent_type = name_to_type.get(agent_name)
            if not agent_type:
                continue

            record = agent_records.get(agent_name)
            if not record:
                continue

            db.refresh(record)

            if agent_data["status"] == "completed":
                record.status = AgentStatus.COMPLETED
                record.output = agent_data["output"]
                record.tokens_used = agent_data["tokens_used"]
                record.prompt_tokens = agent_data["prompt_tokens"]
                record.completion_tokens = agent_data["completion_tokens"]
                record.cost_usd = agent_data["cost_usd"]
                record.duration_seconds = agent_data["duration_seconds"]
                record.model_used = agent_data["model_used"]
            else:
                record.status = AgentStatus.FAILED
                record.error_message = agent_data.get("error", "Unknown error")

            record.completed_at = datetime.utcnow()

        # Update document status
        doc.status = DocumentStatus.COMPLETED
        doc.processing_completed_at = datetime.utcnow()
        if doc.processing_started_at:
            doc.processing_duration_seconds = (
                doc.processing_completed_at - doc.processing_started_at
            ).total_seconds()

        db.commit()

        logger.info(
            f"Agent pipeline complete: {doc.original_filename} | "
            f"{pipeline_result['total_tokens_used']} tokens | "
            f"${pipeline_result['total_cost_usd']:.5f}"
        )

        return {
            "document_id": document_id,
            "pipeline_duration_seconds": pipeline_result["pipeline_duration_seconds"],
            "total_tokens_used": pipeline_result["total_tokens_used"],
            "total_cost_usd": pipeline_result["total_cost_usd"],
            "agents_completed": len([a for a in pipeline_result["agents"].values() if a["status"] == "completed"]),
        }

    except Exception as exc:
        logger.error(f"run_agent_pipeline failed: {exc}\n{traceback.format_exc()}")
        db.rollback()
        try:
            doc = db.query(Document).filter(Document.id == document_id).first()
            if doc:
                doc.status = DocumentStatus.FAILED
                doc.error_message = str(exc)
                db.commit()
        except Exception:
            db.rollback()
        raise self.retry(exc=exc, countdown=60)
    finally:
        db.close()


@celery_app.task(
    bind=True,
    name="app.tasks.document.answer_question_async",
    queue="documents",
    max_retries=2,
)
def answer_question_async(self, document_id: str, question: str) -> dict:
    """Answer a user question asynchronously and store the interaction."""
    db = get_sync_db()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            raise ValueError(f"Document {document_id} not found")
        if not doc.raw_text:
            raise ValueError("Document text not available")

        import time
        start = time.time()

        orchestrator = AgentOrchestrator()
        result = orchestrator.answer_question(doc.raw_text, question)
        duration = round(time.time() - start, 3)

        output = result.get("output", {}) or {}
        interaction = QAInteraction(
            document_id=doc.id,
            question=question,
            answer=output.get("answer", ""),
            confidence=output.get("confidence"),
            sources=output.get("source_quotes", []),
            tokens_used=result.get("tokens_used", 0),
            cost_usd=result.get("cost_usd", 0.0),
            duration_seconds=duration,
        )
        db.add(interaction)
        db.commit()
        db.refresh(interaction)

        return {
            "interaction_id": str(interaction.id),
            "question": question,
            "answer": output.get("answer", ""),
            "confidence": output.get("confidence"),
            "source_quotes": output.get("source_quotes", []),
            "is_answerable": output.get("is_answerable", True),
        }

    except Exception as exc:
        logger.error(f"answer_question_async failed: {exc}")
        db.rollback()
        raise self.retry(exc=exc, countdown=10)
    finally:
        db.close()
