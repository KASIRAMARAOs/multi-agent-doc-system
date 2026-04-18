"""
Agent 1: Summarization Agent

Generates a structured summary of a document including:
- Executive summary
- Key points
- Main topics
- Document metadata (type, length, etc.)
"""
from typing import Any, Dict, List
from app.agents.base import BaseAgent
from app.services.document_parser import get_context_for_llm


class SummarizerAgent(BaseAgent):
    name = "summarizer"
    description = "Generates comprehensive structured summaries of documents"

    system_prompt = """You are an expert document analyst specializing in creating clear, 
comprehensive summaries. Your goal is to distill documents into structured, actionable summaries.

Always respond with valid JSON in exactly this structure:
{
  "executive_summary": "2-3 sentence high-level summary",
  "key_points": ["point 1", "point 2", ...],
  "main_topics": ["topic 1", "topic 2", ...],
  "document_type": "report|article|manual|contract|research|other",
  "estimated_reading_time_minutes": <integer>,
  "language": "detected language",
  "tone": "formal|informal|technical|academic|conversational",
  "target_audience": "description of intended audience",
  "brief_summary": "single paragraph summary (100-150 words)"
}

Key points should be 5-10 concrete takeaways. Main topics should be 3-7 themes.
Be precise and factual. Do not hallucinate or add information not in the document."""

    def build_prompt(self, document_text: str, **kwargs) -> str:
        filename = kwargs.get("filename", "document")
        context = get_context_for_llm(document_text, max_chars=12000)
        return f"""Analyze and summarize the following document.

Filename: {filename}
Document length: {len(document_text)} characters

DOCUMENT CONTENT:
{context}

Provide a comprehensive structured summary as JSON."""

    def parse_output(self, raw: str) -> Dict:
        parsed = self._try_parse_json(raw)
        if parsed:
            # Validate and fill defaults
            return {
                "executive_summary": parsed.get("executive_summary", ""),
                "key_points": parsed.get("key_points", []),
                "main_topics": parsed.get("main_topics", []),
                "document_type": parsed.get("document_type", "other"),
                "estimated_reading_time_minutes": parsed.get("estimated_reading_time_minutes", 0),
                "language": parsed.get("language", "English"),
                "tone": parsed.get("tone", "neutral"),
                "target_audience": parsed.get("target_audience", "General"),
                "brief_summary": parsed.get("brief_summary", ""),
            }
        # Fallback: return raw as summary text
        return {
            "executive_summary": raw[:500],
            "key_points": [],
            "main_topics": [],
            "document_type": "other",
            "estimated_reading_time_minutes": 0,
            "language": "Unknown",
            "tone": "unknown",
            "target_audience": "Unknown",
            "brief_summary": raw[:300],
        }
