import uuid
from datetime import datetime
from enum import Enum as PyEnum
from sqlalchemy import (
    Column, String, Integer, Text, DateTime,
    Enum, JSON, Boolean, Float, ForeignKey, Index
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, declarative_base

Base = declarative_base()


class DocumentStatus(str, PyEnum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentStatus(str, PyEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentType(str, PyEnum):
    SUMMARIZER = "summarizer"
    QA = "qa"
    INSIGHTS = "insights"


class Document(Base):
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(500), nullable=False)
    original_filename = Column(String(500), nullable=False)
    file_type = Column(String(20), nullable=False)   # pdf, txt, docx
    file_size_bytes = Column(Integer, nullable=False)
    file_path = Column(String(1000), nullable=True)

    # Extracted text
    raw_text = Column(Text, nullable=True)
    text_length = Column(Integer, default=0)
    page_count = Column(Integer, default=0)
    word_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)

    # Processing state
    status = Column(Enum(DocumentStatus), default=DocumentStatus.UPLOADED, nullable=False, index=True)
    celery_task_id = Column(String(255), nullable=True, index=True)
    error_message = Column(Text, nullable=True)

    # Processing timing
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    processing_started_at = Column(DateTime, nullable=True)
    processing_completed_at = Column(DateTime, nullable=True)
    processing_duration_seconds = Column(Float, nullable=True)

    # Metadata
    metadata = Column(JSON, default=dict)
    tags = Column(JSON, default=list)

    # Relationships
    agent_results = relationship("AgentResult", back_populates="document",
                                 cascade="all, delete-orphan", lazy="dynamic")

    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_created_at", "created_at"),
    )

    def __repr__(self):
        return f"<Document id={self.id} filename={self.original_filename} status={self.status}>"


class AgentResult(Base):
    __tablename__ = "agent_results"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"),
                         nullable=False, index=True)
    agent_type = Column(Enum(AgentType), nullable=False, index=True)
    status = Column(Enum(AgentStatus), default=AgentStatus.PENDING, nullable=False)

    # Input / Output
    input_summary = Column(Text, nullable=True)   # what the agent was given
    output = Column(JSON, nullable=True)           # structured result
    raw_output = Column(Text, nullable=True)       # raw LLM response

    # Performance
    tokens_used = Column(Integer, default=0)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    duration_seconds = Column(Float, nullable=True)
    model_used = Column(String(100), nullable=True)

    error_message = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

    document = relationship("Document", back_populates="agent_results")

    __table_args__ = (
        Index("ix_agent_results_document_agent", "document_id", "agent_type"),
    )

    def __repr__(self):
        return f"<AgentResult doc={self.document_id} agent={self.agent_type} status={self.status}>"


class QAInteraction(Base):
    """Stores Q&A interactions for a document."""
    __tablename__ = "qa_interactions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"),
                         nullable=False, index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=True)
    confidence = Column(Float, nullable=True)
    sources = Column(JSON, default=list)   # relevant text chunks used
    tokens_used = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    duration_seconds = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
