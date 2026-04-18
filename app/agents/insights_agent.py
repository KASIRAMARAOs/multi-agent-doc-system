"""
Agent 3: Insights & Analysis Agent

Goes beyond summarization to generate:
- Key insights and patterns
- Sentiment and tone analysis
- Action items and recommendations
- Risk factors and opportunities
- Entity extraction (people, orgs, dates, numbers)
- Critical evaluation
"""
from typing import Any, Dict, List
from app.agents.base import BaseAgent
from app.services.document_parser import get_context_for_llm


class InsightsAgent(BaseAgent):
    name = "insights"
    description = "Generates deep insights, patterns, entities, and recommendations from documents"

    system_prompt = """You are a senior analyst with expertise in extracting strategic insights, 
patterns, and actionable intelligence from documents. You think critically and analytically.

Always respond with valid JSON in exactly this structure:
{
  "key_insights": [
    {
      "insight": "specific insight statement",
      "importance": "high|medium|low",
      "evidence": "supporting quote or reference from document",
      "category": "strategic|operational|financial|technical|risk|opportunity"
    }
  ],
  "sentiment": {
    "overall": "positive|negative|neutral|mixed",
    "score": -1.0 to 1.0,
    "reasoning": "brief explanation"
  },
  "action_items": ["actionable recommendation 1", "actionable recommendation 2", ...],
  "risks": [
    {"risk": "risk description", "severity": "high|medium|low", "mitigation": "suggested mitigation"}
  ],
  "opportunities": ["opportunity 1", "opportunity 2", ...],
  "entities": {
    "people": ["name 1", "name 2"],
    "organizations": ["org 1", "org 2"],
    "locations": ["location 1"],
    "dates": ["date 1"],
    "key_numbers": ["metric 1", "metric 2"],
    "technologies": ["tech 1", "tech 2"]
  },
  "critical_evaluation": {
    "strengths": ["strength 1", "strength 2"],
    "weaknesses": ["weakness 1"],
    "gaps": ["information gap 1"],
    "credibility_assessment": "assessment of document's credibility and completeness"
  },
  "related_concepts": ["concept 1", "concept 2", "concept 3"]
}

Be analytical and precise. Base all insights strictly on document content."""

    def build_prompt(self, document_text: str, **kwargs) -> str:
        filename = kwargs.get("filename", "document")
        context = get_context_for_llm(document_text, max_chars=12000)
        return f"""Perform a deep analytical review of the following document and extract 
comprehensive insights, patterns, entities, and strategic intelligence.

Filename: {filename}

DOCUMENT CONTENT:
{context}

Provide your complete analysis as JSON. Be specific and evidence-based."""

    def parse_output(self, raw: str) -> Dict:
        parsed = self._try_parse_json(raw)
        if parsed:
            return {
                "key_insights": parsed.get("key_insights", []),
                "sentiment": parsed.get("sentiment", {
                    "overall": "neutral", "score": 0.0, "reasoning": ""
                }),
                "action_items": parsed.get("action_items", []),
                "risks": parsed.get("risks", []),
                "opportunities": parsed.get("opportunities", []),
                "entities": parsed.get("entities", {
                    "people": [], "organizations": [], "locations": [],
                    "dates": [], "key_numbers": [], "technologies": []
                }),
                "critical_evaluation": parsed.get("critical_evaluation", {
                    "strengths": [], "weaknesses": [], "gaps": [],
                    "credibility_assessment": ""
                }),
                "related_concepts": parsed.get("related_concepts", []),
            }
        return {
            "key_insights": [{"insight": raw[:300], "importance": "medium",
                               "evidence": "", "category": "general"}],
            "sentiment": {"overall": "neutral", "score": 0.0, "reasoning": "Parse failed"},
            "action_items": [],
            "risks": [],
            "opportunities": [],
            "entities": {
                "people": [], "organizations": [], "locations": [],
                "dates": [], "key_numbers": [], "technologies": []
            },
            "critical_evaluation": {
                "strengths": [], "weaknesses": [], "gaps": [],
                "credibility_assessment": "Unable to parse"
            },
            "related_concepts": [],
        }
