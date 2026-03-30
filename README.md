LLM-based QA pipeline that evaluates GPT-4o vs Llama 3.3 70B on financial questions from SEC 10-K filings.

## Setup

```
pip install openai pandas sentence-transformers
export OPENAI_API_KEY="your-key"
export GROQ_API_KEY="your-key"
python main.py
python evaluate.py
```

## Project Structure

```
Michael Nweze PWC financial qa/
├── data/
│   └── data_50.csv
├── outputs/
│   ├── predictions_gpt_4o.jsonl
│   └── predictions_llama_3_70b.jsonl
├── evaluation/
│   ├── evaluation_report.md
│   ├── evaluation_gpt_4o.json
│   ├── evaluation_llama_3_70b.json
│   └── model_comparison.json
├── config.py
├── models.py
├── mock_models.py
├── pipeline.py
├── evaluate.py
├── main.py
├── QA_Evaluation_Findings.pptx
└── README.md
```

## Design Decisions

### Why GPT-4o vs Llama 3.3 70B?

I wanted to mirror a real production decision: pay for a commercial API or go open-source? This is especially relevant in finance because:

- **Data privacy** - 10-K filings are sensitive. Open-source models can be self-hosted so data stays in-house.
- **Cost** - Llama 3.3 via Groq costs 82% less. At 10,000 queries/day that adds up fast.
- **Vendor lock-in** - relying on one API provider is a risk.

I picked the 70B model (not 8B) so the comparison would actually be fair. The 8B would lose on everything and the analysis wouldn't be very interesting.

### Why stratified sampling?

The first 50 rows of the raw dataset are all NVIDIA - not useful for understanding how the models handle different companies and sectors. Instead I picked 1 random sample from each of 50 different tickers (seed=42):

Tech (NVDA, AAPL, META, GOOGL...), Finance (JPM, GS, BAC...), Retail (WMT, COST, HD...), Healthcare (JNJ, LLY, GILD...), Consumer (KO, NKE, SBUX...)

This gives me 13 industry sectors for per-sector error analysis.

### Prompt design

Same prompt for both models so the comparison is fair. Key decisions:

- 2 few-shot examples (one answer, one abstention). I used Caterpillar (CAT) for the example so I removed CAT from the eval dataset and swapped in Comcast (CMCSA) to avoid leakage.
- Structured JSON output with 5 fields: answer, confidence, reasoning, evidence, answer_type
- Model has to cite the exact evidence it used, which I check against the source context for hallucination detection
- Temperature 0 for reproducibility
- Optional chain-of-thought mode (--cot flag) for step-by-step reasoning

### Evaluation

Four metrics, each capturing something different:

| Metric | What it measures |
|--------|-----------------|
| Exact Match | Identical after normalisation (strict) |
| Token F1 | Word overlap with partial credit |
| ROUGE-L | Longest common subsequence (word order matters) |
| Semantic Similarity | Embedding-based (all-MiniLM-L6-v2) |

I also run: grounding verification (hallucination check), confidence calibration analysis, per-answer-type breakdown, per-sector breakdown, and error analysis (worst samples + overconfident predictions).

Metrics are implemented from scratch rather than using nltk/sklearn to keep dependencies minimal and show understanding of the underlying algorithms.

### What I didn't do

- **RAG** - not permitted, answers must come from provided context only
- **Fine-tuning** - out of scope for this assessment, but would be a natural next step

## Running it

```
python main.py                  # both models
python main.py --model gpt-4o   # single model
python main.py --cot             # chain-of-thought mode
python evaluate.py               # run evaluation
```

## Dependencies

- Python 3.10+
- openai (works with both OpenAI and Groq APIs)
- pandas
- sentence-transformers (for embedding-based similarity)

## Known issues

- Groq latency was higher than expected (~3.4s avg) - may vary by time of day
- Embedding model is general-purpose, not finance-specific. A domain-adapted model would likely do better on financial terminology.
- 50 samples is enough to see patterns but not enough for statistical significance

## Reproducibility

- Random seed: 42
- Temperature: 0
- All config in config.py
- JSONL outputs have full input/output records for auditability
