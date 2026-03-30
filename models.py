"""
models.py: handles API calls to both OpenAI and Groq.
Both use the same API spec so one client works for both.
"""

import json
import time
from dataclasses import dataclass
from typing import Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

import config
from config import MODELS, SYSTEM_PROMPT, SYSTEM_PROMPT_COT, USER_PROMPT_TEMPLATE


@dataclass
class ModelResponse:
    answer: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    evidence: str = ""
    answer_type: str = ""
    cot_reasoning: str = ""
    raw_response: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    model_name: str = ""
    error: Optional[str] = None


def create_client(model_key: str) -> OpenAI:
    import os
    model_config = MODELS[model_key]

    if OpenAI is None:
        raise ImportError("openai package required. Install with: pip install openai")

    api_key = os.getenv(model_config["api_key_env"], "")
    if not api_key:
        raise ValueError(f"API key not set. Run: export {model_config['api_key_env']}=\"your-key\"")

    return OpenAI(api_key=api_key, base_url=model_config["base_url"])


def parse_model_output(raw_text: str) -> tuple[dict, str]:
    """
    Parse JSON from the model response. Models sometimes wrap it in
    markdown blocks or (in CoT mode) write reasoning before the JSON,
    so this handles both cases.
    """
    cleaned = raw_text.strip()

    # strip markdown code blocks
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    # try as pure JSON first
    try:
        return json.loads(cleaned), ""
    except json.JSONDecodeError:
        pass

    # try extracting JSON from mixed text (CoT reasoning + JSON)
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start != -1 and end > start:
        cot_text = cleaned[:start].strip()
        try:
            return json.loads(cleaned[start:end]), cot_text
        except json.JSONDecodeError:
            pass

    # give up - return error but don't crash
    return {
        "answer": raw_text,
        "confidence": 0.0,
        "reasoning": "PARSE_ERROR: Model did not return valid JSON",
        "evidence": "",
        "answer_type": "unknown",
    }, ""


def query_model(model_key: str, question: str, context: str) -> ModelResponse:
    """Send question + context to a model and get back a structured response."""
    model_config = MODELS[model_key]
    active_prompt = SYSTEM_PROMPT_COT if config.USE_COT else SYSTEM_PROMPT
    user_message = USER_PROMPT_TEMPLATE.format(context=context, question=question)

    try:
        client = create_client(model_key)
        start_time = time.time()

        response = client.chat.completions.create(
            model=model_config["model_name"],
            messages=[
                {"role": "system", "content": active_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=model_config["temperature"],
            max_tokens=model_config["max_tokens"],
        )

        latency_ms = (time.time() - start_time) * 1000
        raw_text = response.choices[0].message.content
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        parsed, cot_text = parse_model_output(raw_text)

        return ModelResponse(
            answer=parsed.get("answer", ""),
            confidence=float(parsed.get("confidence", 0.0)),
            reasoning=parsed.get("reasoning", ""),
            evidence=parsed.get("evidence", ""),
            answer_type=parsed.get("answer_type", "unknown"),
            cot_reasoning=cot_text,
            raw_response=raw_text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=model_key,
            error=None,
        )

    except Exception as e:
        # don't crash the whole run if one call fails
        return ModelResponse(
            answer="",
            confidence=0.0,
            reasoning=f"API_ERROR: {str(e)}",
            evidence="",
            answer_type="error",
            raw_response="",
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            model_name=model_key,
            error=str(e),
        )
