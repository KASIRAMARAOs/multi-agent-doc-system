"""
Agent 2: Q&A Agent

Generates a set of self-contained Q&A pairs from the document,
AND supports answering user-provided questions against the document.
"""
import re
from typing import Any, Dict, List, Optional
from app.agents.base import BaseAgent
from app.services.document_parser import get_context_for_llm, chunk_text


class QAAgent(BaseAgent):
    name = "qa"
    description = "Generates Q&A pairs and answers questions about documents"

    system_prompt = """You are an expert at understanding documents and generating insightful 
question-and-answer pairs. You extract the most important information through targeted questions.

When generating Q&A pairs, respond with valid JSON:
{
  "qa_pairs": [
    {
      "question": "specific question about the document",
      "answer": "comprehensive answer based solely on document content",
      "category": "factual|conceptual|analytical|definitional",
      "confidence": 0.0-1.0
    }
  ],
  "document_coverage": "brief note on what aspects are well covered vs missing"
}

When answering a specific question, respond with valid JSON:
{
  "answer": "detailed answer based on document",
  "confidence": 0.0-1.0,
  "source_quotes": ["relevant quote 1", "relevant quote 2"],
  "reasoning": "brief explanation of how answer was derived",
  "is_answerable": true|false,
  "unanswerable_reason": "if not answerable, explain why"
}

Base all answers strictly on the provided document content. 
If information is not in the document, say so clearly."""

    def build_prompt(self, document_text: str, **kwargs) -> str:
        context = get_context_for_llm(document_text, max_chars=12000)
        user_question = kwargs.get("question")

        if user_question:
            return f"""Answer the following question based ONLY on the provided document.

QUESTION: {user_question}

DOCUMENT CONTENT:
{context}

Provide a detailed, accurate answer as JSON. If the document doesn't contain 
enough information to answer, set is_answerable to false."""
        else:
            num_pairs = kwargs.get("num_pairs", 8)
            return f"""Generate {num_pairs} insightful question-and-answer pairs from this document.
Cover the most important facts, concepts, and insights.

DOCUMENT CONTENT:
{context}

Generate comprehensive Q&A pairs as JSON."""

    def parse_output(self, raw: str) -> Dict:
        parsed = self._try_parse_json(raw)
        if parsed:
            # Auto-detect if it's a Q&A list or single answer
            if "qa_pairs" in parsed:
                return {
                    "qa_pairs": [
                        {
                            "question": item.get("question", ""),
                            "answer": item.get("answer", ""),
                            "category": item.get("category", "factual"),
                            "confidence": float(item.get("confidence", 0.8)),
                        }
                        for item in parsed.get("qa_pairs", [])
                    ],
                    "document_coverage": parsed.get("document_coverage", ""),
                }
            elif "answer" in parsed:
                return {
                    "answer": parsed.get("answer", ""),
                    "confidence": float(parsed.get("confidence", 0.0)),
                    "source_quotes": parsed.get("source_quotes", []),
                    "reasoning": parsed.get("reasoning", ""),
                    "is_answerable": parsed.get("is_answerable", True),
                    "unanswerable_reason": parsed.get("unanswerable_reason"),
                }
        return {"raw_response": raw, "error": "Could not parse structured output"}

    def answer_question(self, document_text: str, question: str) -> Any:
        """Answer a specific user question against the document."""
        return self.run(document_text, question=question)

    def generate_qa_pairs(self, document_text: str, num_pairs: int = 8) -> Any:
        """Generate auto Q&A pairs from the document."""
        return self.run(document_text, num_pairs=num_pairs)
