"""
Agent Orchestrator

Coordinates the multi-agent pipeline:
1. SummarizerAgent  → structured document summary
2. QAAgent          → auto-generated Q&A pairs
3. InsightsAgent    → deep insights + entity extraction

Runs agents in parallel where possible, handles failures gracefully.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Optional

from app.agents.summarizer import SummarizerAgent
from app.agents.qa_agent import QAAgent
from app.agents.insights_agent import InsightsAgent
from app.agents.base import AgentResult

logger = logging.getLogger(__name__)

AGENT_REGISTRY = {
    "summarizer": SummarizerAgent,
    "qa": QAAgent,
    "insights": InsightsAgent,
}


class AgentOrchestrator:
    """
    Orchestrates the multi-agent document processing pipeline.
    
    Pipeline architecture:
    
    Document Text
         │
         ├──► SummarizerAgent  (always runs first, output can inform others)
         │
         ├──► QAAgent          (runs in parallel with InsightsAgent)
         │
         └──► InsightsAgent    (runs in parallel with QAAgent)
    
    All agents receive the full document text.
    Results are collected and returned as a unified report.
    """

    def __init__(self, parallel: bool = True):
        self.parallel = parallel
        self.summarizer = SummarizerAgent()
        self.qa_agent = QAAgent()
        self.insights_agent = InsightsAgent()

    def run_all(self, document_text: str, filename: str = "document") -> Dict[str, Any]:
        """
        Run all three agents and return combined results.
        Uses thread parallelism for QA + Insights agents.
        """
        start_time = time.time()
        results = {}
        total_tokens = 0
        total_cost = 0.0

        logger.info(f"Starting multi-agent pipeline for: {filename}")

        # Step 1: Summarizer always runs first (fast, output available for context)
        logger.info("Running SummarizerAgent...")
        summary_result = self.summarizer.run(document_text, filename=filename)
        results["summarizer"] = self._format_result("summarizer", summary_result)
        total_tokens += summary_result.tokens_used
        total_cost += summary_result.cost_usd

        # Step 2: QA + Insights run in parallel
        if self.parallel:
            logger.info("Running QA + Insights agents in parallel...")
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {
                    executor.submit(
                        self.qa_agent.run, document_text, filename=filename
                    ): "qa",
                    executor.submit(
                        self.insights_agent.run, document_text, filename=filename
                    ): "insights",
                }
                for future in as_completed(futures):
                    agent_name = futures[future]
                    try:
                        result: AgentResult = future.result(timeout=120)
                        results[agent_name] = self._format_result(agent_name, result)
                        total_tokens += result.tokens_used
                        total_cost += result.cost_usd
                    except Exception as e:
                        logger.error(f"Agent [{agent_name}] failed: {e}")
                        results[agent_name] = {
                            "status": "failed",
                            "error": str(e),
                            "output": None,
                        }
        else:
            # Sequential fallback
            for agent_name, agent in [("qa", self.qa_agent), ("insights", self.insights_agent)]:
                logger.info(f"Running {agent_name} agent...")
                result = agent.run(document_text, filename=filename)
                results[agent_name] = self._format_result(agent_name, result)
                total_tokens += result.tokens_used
                total_cost += result.cost_usd

        total_duration = round(time.time() - start_time, 3)
        logger.info(
            f"Multi-agent pipeline complete: {total_duration}s | "
            f"tokens={total_tokens} | cost=${total_cost:.5f}"
        )

        return {
            "pipeline_duration_seconds": total_duration,
            "total_tokens_used": total_tokens,
            "total_cost_usd": round(total_cost, 6),
            "agents": results,
        }

    def run_single_agent(self, agent_name: str, document_text: str, **kwargs) -> Dict:
        """Run a specific agent by name."""
        agent_class = AGENT_REGISTRY.get(agent_name)
        if not agent_class:
            raise ValueError(f"Unknown agent: {agent_name}. Available: {list(AGENT_REGISTRY.keys())}")
        agent = agent_class()
        result = agent.run(document_text, **kwargs)
        return self._format_result(agent_name, result)

    def answer_question(self, document_text: str, question: str) -> Dict:
        """Use the QA agent to answer a specific user question."""
        logger.info(f"QA agent answering: {question[:100]}...")
        result = self.qa_agent.run(document_text, question=question)
        return self._format_result("qa", result)

    @staticmethod
    def _format_result(agent_name: str, result: AgentResult) -> Dict:
        return {
            "status": "completed" if result.success else "failed",
            "agent": agent_name,
            "output": result.output,
            "tokens_used": result.tokens_used,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cost_usd": result.cost_usd,
            "duration_seconds": result.duration_seconds,
            "model_used": result.model_used,
            "error": result.error,
        }
