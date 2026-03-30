"""
mock_models.py: generates synthetic model outputs for testing.
Useful for running the pipeline without API keys during development.
"""

import random
import re
import config
from models import ModelResponse


def extract_key_sentences(context):
    sentences = re.split(r'(?<=[.!?])\s+', context.strip())
    return [s for s in sentences if len(s) > 20]


def _cot_text(question, context, is_abstention):
    if not config.USE_COT:
        return ""
    if is_abstention:
        return f"The question asks: \"{question[:80]}\" but the context doesn't have what's needed."
    return f"The question asks: \"{question[:80]}\" and the context has relevant info."


def simulate_gpt4o(question, context, sample_id):
    rng = random.Random(sample_id * 100 + 1)
    sentences = extract_key_sentences(context)

    if not sentences:
        return ModelResponse(
            answer="INSUFFICIENT_INFORMATION", confidence=0.0,
            reasoning="Context too brief.", evidence="", answer_type="factual",
            cot_reasoning=_cot_text(question, context, True),
            latency_ms=rng.uniform(800, 2000),
            input_tokens=len(context.split()) + len(question.split()) + 200,
            output_tokens=rng.randint(50, 100),
            model_name="gpt-4o", error=None,
        )

    n = min(rng.choice([1, 1, 1, 2]), len(sentences))
    answer = " ".join(sentences[:n])

    return ModelResponse(
        answer=answer,
        confidence=rng.choice([0.85, 0.90, 0.92, 0.95, 0.98]),
        reasoning=f"Context directly addresses the question.",
        evidence=sentences[0],
        answer_type=_classify(question),
        cot_reasoning=_cot_text(question, context, False),
        latency_ms=rng.uniform(800, 2500),
        input_tokens=len(context.split()) + len(question.split()) + 200,
        output_tokens=rng.randint(60, 150),
        model_name="gpt-4o", error=None,
    )


def simulate_llama3_70b(question, context, sample_id):
    rng = random.Random(sample_id * 100 + 2)
    sentences = extract_key_sentences(context)

    if not sentences:
        return ModelResponse(
            answer="INSUFFICIENT_INFORMATION", confidence=0.0,
            reasoning="Not enough info in the context.", evidence="", answer_type="factual",
            cot_reasoning=_cot_text(question, context, True),
            latency_ms=rng.uniform(100, 400),
            input_tokens=len(context.split()) + len(question.split()) + 200,
            output_tokens=rng.randint(50, 100),
            model_name="llama-3-70b", error=None,
        )

    n = min(rng.choice([1, 1, 2, 2, 3]), len(sentences))
    answer = " ".join(sentences[:n])

    # llama sometimes adds a verbose prefix
    if rng.random() < 0.3:
        prefix = rng.choice(["Based on the provided context, ", "According to the filing, "])
        answer = prefix + answer[0].lower() + answer[1:]

    return ModelResponse(
        answer=answer,
        confidence=rng.choice([0.75, 0.80, 0.85, 0.88, 0.90, 0.95]),
        reasoning=f"The context has relevant information for this question.",
        evidence=sentences[0] if rng.random() < 0.8 else rng.choice(sentences),
        answer_type=_classify(question),
        cot_reasoning=_cot_text(question, context, False),
        latency_ms=rng.uniform(80, 400),
        input_tokens=len(context.split()) + len(question.split()) + 200,
        output_tokens=rng.randint(70, 180),
        model_name="llama-3-70b", error=None,
    )


def _classify(question):
    q = question.lower()
    if any(w in q for w in ["how much", "how many", "percentage", "revenue", "cost", "$"]):
        return "numerical"
    if any(w in q for w in ["who is", "who was", "name of"]):
        return "entity"
    if any(w in q for w in ["is it", "does it", "did", "are there"]):
        return "yes_no"
    if any(w in q for w in ["what are", "list", "which factors"]):
        return "list"
    if any(w in q for w in ["how does", "why", "explain", "describe"]):
        return "descriptive"
    return "factual"


def run_test_query(model_key, question, context, sample_id):
    if model_key == "gpt-4o":
        return simulate_gpt4o(question, context, sample_id)
    elif model_key == "llama-3-70b":
        return simulate_llama3_70b(question, context, sample_id)
    else:
        raise ValueError(f"Unknown model: {model_key}")
