from celery import Celery
from app.core.config import get_settings

settings = get_settings()


def create_celery_app() -> Celery:
    app = Celery(
        "ai_document_processor",
        broker=settings.CELERY_BROKER_URL,
        backend=settings.CELERY_RESULT_BACKEND,
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        task_soft_time_limit=600,   # 10 min soft limit (LLM can be slow)
        task_time_limit=900,         # 15 min hard limit
        result_expires=86400,
        worker_prefetch_multiplier=1,
        worker_max_tasks_per_child=50,
        task_default_queue="documents",
        task_queues={
            "documents": {"exchange": "documents", "routing_key": "documents"},
        },
    )
    app.autodiscover_tasks(["app.tasks"])
    return app


celery_app = create_celery_app()
