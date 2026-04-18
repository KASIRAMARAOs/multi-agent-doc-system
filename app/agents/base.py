"""
Base Agent class for the multi-agent document processing system.
Each agent wraps an OpenAI API call with retry logic, token tracking,
cost estimation, and structured output parsing.
"""
import time
import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from openai import OpenAI, APIError, RateLimitError, APIConnectionError
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# GPT-4o-mini pricing (per 1K tokens, as of 2024)
COST_PER_1K = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = COST_PER_1K.get(model, COST_PER_1K["gpt-4o-mini"])
    cost = (prompt_tokens / 1000 * pricing["input"]) + (completion_tokens / 1000 * pricing["output"])
    return round(cost, 6)


class AgentResult:
    def __init__(
        self,
        success: bool,
        output: Any,
        raw_output: str = "",
        tokens_used: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        duration_seconds: float = 0.0,
        model_used: str = "",
        error: Optional[str] = None,
    ):
        self.success = success
        self.output = output
        self.raw_output = raw_output
        self.tokens_used = tokens_used
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.cost_usd = cost_usd
        self.duration_seconds = duration_seconds
        self.model_used = model_used
        self.error = error


class BaseAgent(ABC):
    """Abstract base for all document processing agents."""

    name: str = "base_agent"
    description: str = ""
    system_prompt: str = ""

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL
        self.max_tokens = settings.OPENAI_MAX_TOKENS
        self.temperature = settings.OPENAI_TEMPERATURE

    @abstractmethod
    def build_prompt(self, context: str, **kwargs) -> str:
        """Build the user prompt for this agent."""
        pass

    @abstractmethod
    def parse_output(self, raw: str) -> Any:
        """Parse raw LLM output into structured result."""
        pass

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
        reraise=True,
    )
    def _call_llm(self, messages: list) -> tuple:
        """Make the actual OpenAI API call with retry."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        content = response.choices[0].message.content or ""
        usage = response.usage
        return content, usage

    def run(self, document_text: str, **kwargs) -> AgentResult:
        """Execute the agent pipeline: build prompt → call LLM → parse output."""
        start_time = time.time()

        try:
            user_prompt = self.build_prompt(document_text, **kwargs)
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            logger.info(f"Agent [{self.name}] calling {self.model}...")
            raw_output, usage = self._call_llm(messages)

            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0
            cost = estimate_cost(self.model, prompt_tokens, completion_tokens)
            duration = time.time() - start_time

            parsed = self.parse_output(raw_output)

            logger.info(
                f"Agent [{self.name}] completed in {duration:.2f}s | "
                f"tokens={total_tokens} | cost=${cost:.5f}"
            )

            return AgentResult(
                success=True,
                output=parsed,
                raw_output=raw_output,
                tokens_used=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                duration_seconds=round(duration, 3),
                model_used=self.model,
            )

        except (RateLimitError, APIConnectionError, APIError) as e:
            duration = time.time() - start_time
            logger.error(f"Agent [{self.name}] OpenAI API error: {e}")
            return AgentResult(
                success=False,
                output=None,
                duration_seconds=round(duration, 3),
                model_used=self.model,
                error=f"OpenAI API error: {str(e)}",
            )
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Agent [{self.name}] unexpected error: {e}", exc_info=True)
            return AgentResult(
                success=False,
                output=None,
                duration_seconds=round(duration, 3),
                model_used=self.model,
                error=str(e),
            )

    def _try_parse_json(self, text: str) -> Optional[Dict]:
        """Safely attempt to parse JSON from LLM output."""
        text = text.strip()
        # Strip markdown code fences
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON block within text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
        return None
