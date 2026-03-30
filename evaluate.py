"""
evaluate.py: computes metrics, runs analysis, generates comparison report.

Metrics: Exact Match, Token F1, ROUGE-L, Semantic Similarity
Analysis: grounding, confidence calibration, answer types, sectors, errors
"""

import json
import re
import math
import pandas as pd
from pathlib import Path
from collections import Counter

from config import OUTPUTS_DIR, EVALUATION_DIR, ABSTENTION_STRING, MODELS


# ---- Metrics ----

def exact_match(prediction: str, reference: str) -> float:
    """1.0 if normalised texts match exactly, 0.0 otherwise."""
    return 1.0 if _normalise(prediction) == _normalise(reference) else 0.0


def token_f1(prediction: str, reference: str) -> dict:
    """Word-level F1 score using Counter for proper handling of repeated words."""
    pred_toks = _normalise(prediction).split()
    ref_toks = _normalise(reference).split()

    if not pred_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    p = common / len(pred_toks) if pred_toks else 0.0
    r = common / len(ref_toks) if ref_toks else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L using longest common subsequence. Captures word order unlike F1."""
    pred_toks = _normalise(prediction).split()
    ref_toks = _normalise(reference).split()

    if not pred_toks or not ref_toks:
        return 0.0

    lcs = _lcs_length(pred_toks, ref_toks)
    p = lcs / len(pred_toks) if pred_toks else 0.0
    r = lcs / len(ref_toks) if ref_toks else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(f1, 4)


def _lcs_length(a, b):
    """Standard DP approach for LCS."""
    n, m = len(a), len(b)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i-1] == b[j-1]:
                t[i][j] = t[i-1][j-1] + 1
            else:
                t[i][j] = max(t[i-1][j], t[i][j-1])
    return t[n][m]


def _sem_sim_proxy(prediction, reference):
    """Fallback when sentence-transformers isn't installed."""
    em = exact_match(prediction, reference)
    f1 = token_f1(prediction, reference)
    rl = rouge_l(prediction, reference)
    return round(0.4 * f1["f1"] + 0.4 * rl + 0.2 * em, 4)


# Embedding model - loaded once
_model = None
_has_embeddings = False

try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer('all-MiniLM-L6-v2')
    _has_embeddings = True
    print("Embedding model loaded: all-MiniLM-L6-v2")
except ImportError:
    print("sentence-transformers not installed - using proxy for semantic similarity.")
    print("Install with: pip install sentence-transformers")


def cosine_sim(a, b):
    """Cosine similarity implemented from scratch (avoids numpy dependency)."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def semantic_similarity(prediction, reference):
    if not prediction.strip() or not reference.strip():
        return 0.0
    if _has_embeddings and _model is not None:
        emb = _model.encode([prediction, reference], show_progress_bar=False)
        return round(max(0.0, cosine_sim(emb[0].tolist(), emb[1].tolist())), 4)
    return _sem_sim_proxy(prediction, reference)


def _normalise(text):
    text = text.lower().strip()
    text = re.sub(r'(\d)\.(\d)', r'\1DECIMALDOT\2', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = text.replace('DECIMALDOT', '.')
    return re.sub(r'\s+', ' ', text).strip()


# ---- Evaluation pipeline ----

def load_predictions(model_key):
    filename = f"predictions_{model_key.replace('-', '_')}.jsonl"
    filepath = OUTPUTS_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Predictions file not found: {filepath}")
    records = []
    with open(filepath) as f:
        for line in f:
            records.append(json.loads(line))
    print(f"Loaded {len(records)} predictions from {filepath}")
    return records


def evaluate_predictions(records):
    per_sample = []
    model_name = records[0]["model_name"] if records else "unknown"

    for rec in records:
        pred = rec["predicted_answer"]
        ref = rec["reference_answer"]

        if rec["is_abstention"]:
            metrics = {
                "sample_id": rec["sample_id"], "ticker": rec["ticker"],
                "is_abstention": True,
                "exact_match": 0.0, "token_f1": 0.0, "token_precision": 0.0,
                "token_recall": 0.0, "rouge_l": 0.0, "semantic_similarity": 0.0,
                "confidence": rec["confidence"], "answer_type": rec["answer_type"],
                "evidence_grounded": rec["evidence_grounded"],
                "latency_ms": rec["latency_ms"],
            }
        else:
            em = exact_match(pred, ref)
            f1 = token_f1(pred, ref)
            rl = rouge_l(pred, ref)
            ss = semantic_similarity(pred, ref)

            metrics = {
                "sample_id": rec["sample_id"], "ticker": rec["ticker"],
                "is_abstention": False,
                "exact_match": em, "token_f1": f1["f1"],
                "token_precision": f1["precision"], "token_recall": f1["recall"],
                "rouge_l": rl, "semantic_similarity": ss,
                "confidence": rec["confidence"], "answer_type": rec["answer_type"],
                "evidence_grounded": rec["evidence_grounded"],
                "latency_ms": rec["latency_ms"],
            }
        per_sample.append(metrics)

    answered = [s for s in per_sample if not s["is_abstention"]]

    return {
        "model_name": model_name,
        "per_sample": per_sample,
        "summary": _summary(answered, per_sample, model_name, records),
        "abstention_analysis": _abstentions(per_sample),
        "confidence_analysis": _confidence(per_sample),
        "answer_type_analysis": _by_answer_type(per_sample),
        "error_analysis": _errors(per_sample, records),
        "sector_analysis": _by_sector(per_sample),
    }


def _summary(answered, all_samples, model_name, records):
    total = len(all_samples)
    n = len(answered)
    abstained = total - n

    if n > 0:
        avg_em = sum(s["exact_match"] for s in answered) / n
        avg_f1 = sum(s["token_f1"] for s in answered) / n
        avg_rl = sum(s["rouge_l"] for s in answered) / n
        avg_ss = sum(s["semantic_similarity"] for s in answered) / n
        avg_p = sum(s["token_precision"] for s in answered) / n
        avg_r = sum(s["token_recall"] for s in answered) / n
    else:
        avg_em = avg_f1 = avg_rl = avg_ss = avg_p = avg_r = 0.0

    grounded = sum(1 for s in answered if s["evidence_grounded"])
    gr_rate = grounded / n if n else 0.0

    avg_lat = sum(s["latency_ms"] for s in all_samples) / total if total else 0.0
    avg_conf = sum(s["confidence"] for s in all_samples) / total if total else 0.0

    mc = MODELS.get(model_name, {})
    t_in = sum(r["input_tokens"] for r in records)
    t_out = sum(r["output_tokens"] for r in records)
    cost = t_in / 1000 * mc.get("cost_per_1k_input_tokens", 0) + t_out / 1000 * mc.get("cost_per_1k_output_tokens", 0)

    return {
        "total_samples": total, "answered": n, "abstained": abstained,
        "abstention_rate": round(abstained / total, 3) if total else 0.0,
        "avg_exact_match": round(avg_em, 4), "avg_token_f1": round(avg_f1, 4),
        "avg_token_precision": round(avg_p, 4), "avg_token_recall": round(avg_r, 4),
        "avg_rouge_l": round(avg_rl, 4), "avg_semantic_similarity": round(avg_ss, 4),
        "grounding_rate": round(gr_rate, 4),
        "avg_confidence": round(avg_conf, 4),
        "avg_latency_ms": round(avg_lat, 1),
        "total_cost_usd": round(cost, 4),
    }


def _abstentions(per_sample):
    abst = [s for s in per_sample if s["is_abstention"]]
    by_type = {}
    for s in abst:
        by_type[s["answer_type"]] = by_type.get(s["answer_type"], 0) + 1
    return {
        "total_abstentions": len(abst),
        "total_answers": len(per_sample) - len(abst),
        "abstention_rate": round(len(abst) / len(per_sample), 3) if per_sample else 0.0,
        "abstention_by_type": by_type,
    }


def _confidence(per_sample):
    """Check if confidence scores are well-calibrated (high confidence = high accuracy?)."""
    answered = [s for s in per_sample if not s["is_abstention"]]
    if not answered:
        return {"buckets": []}

    buckets = [
        ("0.0-0.3", 0.0, 0.3), ("0.3-0.5", 0.3, 0.5), ("0.5-0.7", 0.5, 0.7),
        ("0.7-0.9", 0.7, 0.9), ("0.9-1.0", 0.9, 1.01),
    ]
    results = []
    for label, lo, hi in buckets:
        in_b = [s for s in answered if lo <= s["confidence"] < hi]
        if in_b:
            correct = sum(1 for s in in_b if s["token_f1"] > 0.7)
            results.append({"range": label, "count": len(in_b),
                           "accuracy": round(correct / len(in_b), 3),
                           "avg_f1": round(sum(s["token_f1"] for s in in_b) / len(in_b), 3)})
        else:
            results.append({"range": label, "count": 0, "accuracy": None, "avg_f1": None})
    return {"buckets": results}


def _by_answer_type(per_sample):
    answered = [s for s in per_sample if not s["is_abstention"]]
    types = {}
    for s in answered:
        types.setdefault(s["answer_type"], []).append(s)

    results = {}
    for atype, samples in types.items():
        n = len(samples)
        results[atype] = {
            "count": n,
            "avg_exact_match": round(sum(s["exact_match"] for s in samples) / n, 4),
            "avg_token_f1": round(sum(s["token_f1"] for s in samples) / n, 4),
            "avg_rouge_l": round(sum(s["rouge_l"] for s in samples) / n, 4),
            "avg_semantic_similarity": round(sum(s["semantic_similarity"] for s in samples) / n, 4),
            "avg_confidence": round(sum(s["confidence"] for s in samples) / n, 4),
        }
    return results


def _errors(per_sample, records, top_n=5):
    answered = [s for s in per_sample if not s["is_abstention"]]
    if not answered:
        return {"worst_samples": [], "ungrounded": [], "overconfident": []}

    by_f1 = sorted(answered, key=lambda s: s["token_f1"])
    worst = []
    for s in by_f1[:top_n]:
        rec = next((r for r in records if r["sample_id"] == s["sample_id"]), {})
        worst.append({
            "sample_id": s["sample_id"], "ticker": s["ticker"],
            "token_f1": s["token_f1"], "confidence": s["confidence"],
            "question": rec.get("question", "")[:100],
            "predicted": rec.get("predicted_answer", "")[:150],
            "reference": rec.get("reference_answer", "")[:150],
        })

    ungrounded = [{"sample_id": s["sample_id"], "ticker": s["ticker"]}
                  for s in answered if not s["evidence_grounded"]]

    # overconfident = high confidence but bad answer
    overconfident = [
        {"sample_id": s["sample_id"], "ticker": s["ticker"],
         "confidence": s["confidence"], "token_f1": s["token_f1"]}
        for s in answered if s["confidence"] > 0.8 and s["token_f1"] < 0.5
    ]

    return {
        "worst_samples": worst,
        "ungrounded_count": len(ungrounded), "ungrounded": ungrounded,
        "overconfident_count": len(overconfident), "overconfident": overconfident,
    }


def _by_sector(per_sample):
    from config import TICKER_TO_SECTOR
    answered = [s for s in per_sample if not s["is_abstention"]]

    sectors = {}
    for s in answered:
        sec = TICKER_TO_SECTOR.get(s["ticker"], "Other")
        sectors.setdefault(sec, []).append(s)

    results = {}
    for sec, samples in sorted(sectors.items()):
        n = len(samples)
        results[sec] = {
            "count": n,
            "avg_token_f1": round(sum(s["token_f1"] for s in samples) / n, 4),
            "avg_rouge_l": round(sum(s["rouge_l"] for s in samples) / n, 4),
            "avg_semantic_similarity": round(sum(s["semantic_similarity"] for s in samples) / n, 4),
            "avg_confidence": round(sum(s["confidence"] for s in samples) / n, 4),
        }

    best = max(results.items(), key=lambda x: x[1]["avg_token_f1"]) if results else ("N/A", {})
    worst = min(results.items(), key=lambda x: x[1]["avg_token_f1"]) if results else ("N/A", {})

    return {
        "per_sector": results,
        "best_sector": {"name": best[0], "avg_f1": best[1].get("avg_token_f1", 0)},
        "worst_sector": {"name": worst[0], "avg_f1": worst[1].get("avg_token_f1", 0)},
    }


# ---- Comparison ----

def compare_models(eval_a, eval_b):
    sa, sb = eval_a["summary"], eval_b["summary"]
    na, nb = eval_a["model_name"], eval_b["model_name"]

    metrics = [
        ("Exact Match", "avg_exact_match", "higher"),
        ("Token F1", "avg_token_f1", "higher"),
        ("ROUGE-L", "avg_rouge_l", "higher"),
        ("Semantic Similarity", "avg_semantic_similarity", "higher"),
        ("Grounding Rate", "grounding_rate", "higher"),
        ("Avg Confidence", "avg_confidence", "neutral"),
        ("Abstention Rate", "abstention_rate", "neutral"),
        ("Avg Latency (ms)", "avg_latency_ms", "lower"),
        ("Total Cost (USD)", "total_cost_usd", "lower"),
    ]

    table = []
    wins = {na: 0, nb: 0}
    for name, key, direction in metrics:
        va, vb = sa.get(key, 0), sb.get(key, 0)
        if direction == "higher":
            w = na if va > vb else nb if vb > va else "tie"
        elif direction == "lower":
            w = na if va < vb else nb if vb < va else "tie"
        else:
            w = "neutral"
        if w in wins:
            wins[w] += 1
        table.append({"metric": name, na: va, nb: vb, "winner": w})

    return {"comparison_table": table, "wins": wins, "findings": _findings(eval_a, eval_b)}


def _findings(eval_a, eval_b):
    sa, sb = eval_a["summary"], eval_b["summary"]
    na, nb = eval_a["model_name"], eval_b["model_name"]
    findings = []

    # accuracy
    better = na if sa["avg_token_f1"] > sb["avg_token_f1"] else nb
    gap = abs(sa["avg_token_f1"] - sb["avg_token_f1"])
    findings.append(
        f"{better} achieves higher Token F1 ({max(sa['avg_token_f1'], sb['avg_token_f1']):.3f} vs "
        f"{min(sa['avg_token_f1'], sb['avg_token_f1']):.3f}), indicating "
        f"{'significantly' if gap > 0.1 else 'slightly'} better answer quality."
    )

    # speed
    ratio = sa["avg_latency_ms"] / sb["avg_latency_ms"] if sb["avg_latency_ms"] > 0 else 0
    faster = nb if ratio > 1 else na
    r = max(ratio, 1/ratio) if ratio > 0 else 0
    findings.append(
        f"{faster} is {r:.1f}x faster ({min(sa['avg_latency_ms'], sb['avg_latency_ms']):.0f}ms vs "
        f"{max(sa['avg_latency_ms'], sb['avg_latency_ms']):.0f}ms avg latency)."
    )

    # cost
    cheaper = nb if sa["total_cost_usd"] > sb["total_cost_usd"] else na
    findings.append(
        f"{cheaper} is significantly cheaper (${min(sa['total_cost_usd'], sb['total_cost_usd']):.4f} vs "
        f"${max(sa['total_cost_usd'], sb['total_cost_usd']):.4f} for 50 samples)."
    )

    # biggest answer type gap
    ta = eval_a.get("answer_type_analysis", {})
    tb = eval_b.get("answer_type_analysis", {})
    biggest, btype, bwinner = 0, None, None
    for at in set(ta.keys()) & set(tb.keys()):
        d = abs(ta[at]["avg_token_f1"] - tb[at]["avg_token_f1"])
        if d > biggest:
            biggest, btype = d, at
            bwinner = na if ta[at]["avg_token_f1"] > tb[at]["avg_token_f1"] else nb
    if btype and biggest > 0.05:
        findings.append(f"Largest performance gap is on {btype} questions: {bwinner} leads by {biggest:.3f} F1 points.")

    return findings


# ---- Report ----

def generate_report(eval_a, eval_b, comparison):
    sa, sb = eval_a["summary"], eval_b["summary"]
    na, nb = eval_a["model_name"], eval_b["model_name"]

    lines = []
    lines.append("# Evaluation Report - Financial QA Pipeline\n")
    lines.append(f"**Models compared:** {na} vs {nb}")
    lines.append(f"**Samples:** {sa['total_samples']}\n")

    # summary table
    lines.append("## Performance Summary\n")
    lines.append(f"| Metric | {na} | {nb} |")
    lines.append("|--------|------|------|")
    for key, label in [("avg_token_f1","Token F1"),("avg_rouge_l","ROUGE-L"),("avg_exact_match","Exact Match"),
                        ("avg_semantic_similarity","Semantic Similarity"),("grounding_rate","Grounding Rate"),
                        ("abstention_rate","Abstention Rate"),("avg_confidence","Avg Confidence"),
                        ("avg_latency_ms","Avg Latency"),("total_cost_usd","Total Cost")]:
        va, vb = sa[key], sb[key]
        if "rate" in key.lower():
            lines.append(f"| {label} | {va:.1%} | {vb:.1%} |")
        elif "latency" in key:
            lines.append(f"| {label} | {va:.0f}ms | {vb:.0f}ms |")
        elif "cost" in key:
            lines.append(f"| {label} | ${va:.4f} | ${vb:.4f} |")
        else:
            lines.append(f"| {label} | {va:.4f} | {vb:.4f} |")
    lines.append("")

    # findings
    lines.append("## Key Findings\n")
    for i, f in enumerate(comparison["findings"], 1):
        lines.append(f"{i}. {f}")
    lines.append("")

    # sector analysis
    for ev in [eval_a, eval_b]:
        sec = ev.get("sector_analysis", {})
        if sec and sec.get("per_sector"):
            lines.append(f"## Sector Analysis: {ev['model_name']}\n")
            lines.append("| Sector | Count | Avg F1 | Avg ROUGE-L | Avg Confidence |")
            lines.append("|--------|-------|--------|-------------|----------------|")
            for sn, sd in sorted(sec["per_sector"].items()):
                lines.append(f"| {sn} | {sd['count']} | {sd['avg_token_f1']:.4f} | {sd['avg_rouge_l']:.4f} | {sd['avg_confidence']:.4f} |")
            lines.append(f"\n**Best:** {sec['best_sector']['name']} (F1: {sec['best_sector']['avg_f1']:.4f})")
            lines.append(f"**Worst:** {sec['worst_sector']['name']} (F1: {sec['worst_sector']['avg_f1']:.4f})\n")

    # error analysis
    for ev in [eval_a, eval_b]:
        err = ev.get("error_analysis", {})
        if err and err.get("worst_samples"):
            lines.append(f"## Error Analysis: {ev['model_name']}\n")
            lines.append(f"**Ungrounded evidence:** {err.get('ungrounded_count', 0)}")
            lines.append(f"**Overconfident errors (conf >0.8, F1 <0.5):** {err.get('overconfident_count', 0)}\n")
            lines.append("### Worst samples\n")
            for w in err["worst_samples"][:3]:
                lines.append(f"- **{w['ticker']}** (F1: {w['token_f1']:.3f}, conf: {w['confidence']:.2f})")
                lines.append(f"  - Q: {w['question']}")
                lines.append(f"  - Predicted: {w['predicted'][:100]}...")
                lines.append(f"  - Reference: {w['reference'][:100]}...")
            lines.append("")

    # recommendation
    lines.append("## Recommendation\n")
    f1_winner = na if sa["avg_token_f1"] > sb["avg_token_f1"] else nb
    cost_winner = na if sa["total_cost_usd"] < sb["total_cost_usd"] else nb
    speed_winner = na if sa["avg_latency_ms"] < sb["avg_latency_ms"] else nb

    lines.append(f"**Accuracy leader:** {f1_winner}")
    lines.append(f"**Cost leader:** {cost_winner}")
    lines.append(f"**Speed leader:** {speed_winner}\n")

    if f1_winner == cost_winner:
        lines.append(
            f"**{f1_winner}** is recommended for production. It leads on both accuracy "
            f"(F1: {max(sa['avg_token_f1'], sb['avg_token_f1']):.3f} vs "
            f"{min(sa['avg_token_f1'], sb['avg_token_f1']):.3f}) and cost "
            f"(${min(sa['total_cost_usd'], sb['total_cost_usd']):.4f} vs "
            f"${max(sa['total_cost_usd'], sb['total_cost_usd']):.4f}). "
            f"{speed_winner} is faster ({min(sa['avg_latency_ms'], sb['avg_latency_ms']):.0f}ms vs "
            f"{max(sa['avg_latency_ms'], sb['avg_latency_ms']):.0f}ms), but for batch processing "
            f"of 10-K filings this latency gap isn't a dealbreaker. "
            f"The open-source model also has data privacy advantages for sensitive filings."
        )
    elif cost_winner == speed_winner:
        gap = abs(sa["avg_token_f1"] - sb["avg_token_f1"])
        if gap < 0.05:
            lines.append(f"**{cost_winner}** recommended - faster and cheaper with negligible accuracy gap ({gap:.3f} F1).")
        else:
            lines.append(f"Consider a hybrid: **{cost_winner}** for routine queries, **{f1_winner}** for complex ones.")
    else:
        lines.append(f"**{f1_winner}** leads accuracy, **{cost_winner}** leads cost. Depends on priorities.")

    return "\n".join(lines)


# ---- Save + print ----

def save_evaluation(evaluation, model_key):
    path = EVALUATION_DIR / f"evaluation_{model_key.replace('-', '_')}.json"
    with open(path, "w") as f:
        json.dump(evaluation, f, indent=2)
    print(f"Saved evaluation to {path}")


def save_comparison(comparison):
    path = EVALUATION_DIR / "model_comparison.json"
    with open(path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Saved comparison to {path}")


def print_table(comparison):
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    table = comparison["comparison_table"]
    names = [k for k in table[0].keys() if k not in ("metric", "winner")]
    print(f"{'Metric':<25} {names[0]:<15} {names[1]:<15} {'Winner':<15}")
    print("-" * 70)
    for row in table:
        va, vb = row[names[0]], row[names[1]]
        sa = f"{va:.4f}" if isinstance(va, float) and va < 100 else str(va)
        sb = f"{vb:.4f}" if isinstance(vb, float) and vb < 100 else str(vb)
        print(f"{row['metric']:<25} {sa:<15} {sb:<15} {row['winner']:<15}")
    print("\n" + "-" * 70)
    print("KEY FINDINGS:")
    for i, f in enumerate(comparison["findings"], 1):
        print(f"  {i}. {f}")
    print()


# ---- Main ----

def run_evaluation():
    print("=" * 60)
    print("Running Evaluation")
    print("=" * 60)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    evals = {}
    for mk in ["gpt-4o", "llama-3-70b"]:
        try:
            recs = load_predictions(mk)
            ev = evaluate_predictions(recs)
            save_evaluation(ev, mk)
            evals[mk] = ev

            s = ev["summary"]
            print(f"\n--- {mk} Summary ---")
            print(f"  Token F1:     {s['avg_token_f1']:.4f}")
            print(f"  ROUGE-L:      {s['avg_rouge_l']:.4f}")
            print(f"  Exact Match:  {s['avg_exact_match']:.4f}")
            print(f"  Semantic Sim: {s['avg_semantic_similarity']:.4f}")
            print(f"  Grounding:    {s['grounding_rate']:.1%}")
            print(f"  Abstentions:  {s['abstained']}/{s['total_samples']}")
            print(f"  Avg Latency:  {s['avg_latency_ms']:.0f}ms")
            print(f"  Cost:         ${s['total_cost_usd']:.4f}")

            sec = ev.get("sector_analysis", {})
            if sec.get("per_sector"):
                print(f"\n  Sector breakdown:")
                for sn, sd in sorted(sec["per_sector"].items()):
                    print(f"    {sn:<20} F1: {sd['avg_token_f1']:.3f}  (n={sd['count']})")
                print(f"  Best:  {sec['best_sector']['name']} ({sec['best_sector']['avg_f1']:.3f})")
                print(f"  Worst: {sec['worst_sector']['name']} ({sec['worst_sector']['avg_f1']:.3f})")

            err = ev.get("error_analysis", {})
            if err:
                print(f"\n  Error analysis:")
                print(f"    Ungrounded:     {err.get('ungrounded_count', 0)}")
                print(f"    Overconfident:  {err.get('overconfident_count', 0)}")
                if err.get("worst_samples"):
                    w = err['worst_samples'][0]
                    print(f"    Worst: {w['ticker']} (F1: {w['token_f1']:.3f})")

        except FileNotFoundError as e:
            print(f"Skipping {mk}: {e}")

    if len(evals) == 2:
        comp = compare_models(evals["gpt-4o"], evals["llama-3-70b"])
        save_comparison(comp)
        print_table(comp)

        report = generate_report(evals["gpt-4o"], evals["llama-3-70b"], comp)
        rpath = EVALUATION_DIR / "evaluation_report.md"
        with open(rpath, "w") as f:
            f.write(report)
        print(f"\nReport saved to {rpath}")

    print("\nEvaluation complete!")
    print(f"Results saved to: {EVALUATION_DIR}/")


if __name__ == "__main__":
    run_evaluation()
