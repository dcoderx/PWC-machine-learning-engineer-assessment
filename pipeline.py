"""
pipeline.py: processes each sample through a model and saves results.
"""

import json
import pandas as pd
from pathlib import Path

import config
from config import DATA_FILE, OUTPUTS_DIR, MODELS, ABSTENTION_STRING
from models import query_model, ModelResponse
from mock_models import run_test_query


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)

    required = ["question", "answer", "context", "ticker", "filing"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    if len(df) != 50:
        print(f"WARNING: Expected 50 samples, got {len(df)}")

    print(f"Loaded {len(df)} samples from {DATA_FILE}")
    print(f"Tickers: {df['ticker'].nunique()} unique companies")
    return df


def check_grounding(evidence: str, context: str) -> dict:
   
    if not evidence or not context:
        return {"grounded": False, "overlap_score": 0.0, "evidence_length": 0}

    ev = " ".join(evidence.lower().split())
    ctx = " ".join(context.lower().split())

    exact = ev in ctx

    ev_words = set(ev.split())
    ctx_words = set(ctx.split())
    overlap = len(ev_words & ctx_words) / len(ev_words) if ev_words else 0.0

    return {
        "grounded": exact or overlap >= 0.8,
        "overlap_score": round(overlap, 3),
        "evidence_length": len(evidence),
    }


def process_sample(sample_id: int, row: pd.Series, model_key: str) -> dict:
    question = row["question"]
    context = row["context"]
    reference = row["answer"]
    ticker = row["ticker"]
    filing = row["filing"]

    if config.MOCK_MODE:
        response = run_test_query(model_key, question, context, sample_id)
    else:
        response = query_model(model_key, question, context)

    is_abstention = (
        ABSTENTION_STRING in response.answer.upper()
        or response.confidence == 0.0
    )

    grounding = check_grounding(response.evidence, context)

    return {
        "sample_id": sample_id,
        "question": question,
        "context": context,
        "reference_answer": reference,
        "ticker": ticker,
        "filing": filing,
        "predicted_answer": response.answer,
        "confidence": response.confidence,
        "reasoning": response.reasoning,
        "evidence": response.evidence,
        "answer_type": response.answer_type,
        "model_name": response.model_name,
        "is_abstention": is_abstention,
        "cot_enabled": config.USE_COT,
        "cot_reasoning": response.cot_reasoning,
        "evidence_grounded": grounding["grounded"],
        "evidence_overlap_score": grounding["overlap_score"],
        "latency_ms": round(response.latency_ms, 1),
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "error": response.error,
    }


def run_pipeline(model_key: str) -> list[dict]:
    print(f"\n{'='*60}")
    print(f"Running pipeline: {model_key}")
    print(f"{'='*60}\n")

    df = load_dataset()
    results = []

    for idx, row in df.iterrows():
        result = process_sample(sample_id=idx, row=row, model_key=model_key)
        results.append(result)
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(df)} samples...")

    # save as JSONL (one JSON object per line)
    output_file = OUTPUTS_DIR / f"predictions_{model_key.replace('-', '_')}.jsonl"
    with open(output_file, "w") as f:
        for record in results:
            f.write(json.dumps(record) + "\n")

    print(f"\nSaved {len(results)} predictions to {output_file}")
    _print_summary(results, model_key)
    return results


def _print_summary(results, model_key):
    total = len(results)
    abstentions = sum(1 for r in results if r["is_abstention"])
    errors = sum(1 for r in results if r["error"] is not None)
    grounded = sum(1 for r in results if r["evidence_grounded"])
    valid = [r for r in results if r["error"] is None]

    avg_conf = sum(r["confidence"] for r in valid) / len(valid) if valid else 0
    avg_lat = sum(r["latency_ms"] for r in valid) / len(valid) if valid else 0

    mc = MODELS[model_key]
    t_in = sum(r["input_tokens"] for r in valid)
    t_out = sum(r["output_tokens"] for r in valid)
    cost = t_in / 1000 * mc["cost_per_1k_input_tokens"] + t_out / 1000 * mc["cost_per_1k_output_tokens"]

    print(f"\n--- {model_key} ---")
    print(f"  Samples:     {total}")
    print(f"  Abstentions: {abstentions} ({abstentions/total*100:.0f}%)")
    print(f"  Errors:      {errors}")
    print(f"  Grounded:    {grounded}/{total - abstentions}")
    print(f"  Avg conf:    {avg_conf:.3f}")
    print(f"  Avg latency: {avg_lat:.0f}ms")
    print(f"  Tokens:      {t_in} in / {t_out} out")
    print(f"  Cost:        ${cost:.4f}")
    print()
