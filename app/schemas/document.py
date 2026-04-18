from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from uuid import UUID
from app.db.models import DocumentStatus, AgentStatus, AgentType


class DocumentUploadResponse(BaseModel):
    id: UUID
    filename: str
    original_filename: str
    file_type: str
    file_size_bytes: int
    status: DocumentStatus
    celery_task_id: Optional[str]
    created_at: datetime
    message: str

    class Config:
        from_attributes = True


class AgentResultResponse(BaseModel):
    id: UUID
    agent_type: AgentType
    status: AgentStatus
    output: Optional[Dict[str, Any]]
    tokens_used: int
    cost_usd: float
    duration_seconds: Optional[float]
    model_used: Optional[str]
    error_message: Optional[str]
    completed_at: Optional[datetime]

    class Config:
        from_attributes = True


class DocumentDetailResponse(BaseModel):
    id: UUID
    filename: str
    original_filename: str
    file_type: str
    file_size_bytes: int
    status: DocumentStatus
    text_length: int
    page_count: int
    word_count: int
    chunk_count: int
    error_message: Optional[str]
    created_at: datetime
    processing_started_at: Optional[datetime]
    processing_completed_at: Optional[datetime]
    processing_duration_seconds: Optional[float]
    tags: List[str]
    agent_results: List[AgentResultResponse] = []

    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    documents: List[DocumentDetailResponse]
    total: int
    page: int
    page_size: int
    pages: int


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)

    class Config:
        json_schema_extra = {
            "example": {"question": "What are the main conclusions of this document?"}
        }


class QuestionResponse(BaseModel):
    question: str
    answer: Optional[str]
    confidence: Optional[float]
    source_quotes: List[str] = []
    is_answerable: bool = True
    unanswerable_reason: Optional[str] = None
    tokens_used: int = 0
    cost_usd: float = 0.0
    duration_seconds: Optional[float] = None


class AsyncQuestionResponse(BaseModel):
    task_id: str
    document_id: UUID
    question: str
    message: str = "Question submitted for async processing"


class QAInteractionResponse(BaseModel):
    id: UUID
    document_id: UUID
    question: str
    answer: Optional[str]
    confidence: Optional[float]
    sources: List[str]
    tokens_used: int
    cost_usd: float
    duration_seconds: Optional[float]
    created_at: datetime

    class Config:
        from_attributes = True


class HealthResponse(BaseModel):
    status: str
    database: str
    redis: str
    celery_workers: int
    version: str = "1.0.0"


class ProcessingStatsResponse(BaseModel):
    total_documents: int
    processing_documents: int
    completed_documents: int
    failed_documents: int
    total_tokens_used: int
    total_cost_usd: float
    avg_processing_seconds: Optional[float]
