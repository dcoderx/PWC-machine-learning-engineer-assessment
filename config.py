"""
config.py: all pipeline settings in one place.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "data_50.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

# API keys from env vars
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Model configs: both use OpenAI-compatible API so same client works for both
MODELS = {
    "gpt-4o": {
        "provider": "openai",
        "model_name": "gpt-4o",
        "api_key_env": "OPENAI_API_KEY",
        "base_url": "https://api.openai.com/v1",
        "temperature": 0,
        "max_tokens": 1024,
        "cost_per_1k_input_tokens": 0.0025,
        "cost_per_1k_output_tokens": 0.01,
    },
    "llama-3-70b": {
        "provider": "groq",
        "model_name": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "temperature": 0,
        "max_tokens": 1024,
        "cost_per_1k_input_tokens": 0.00059,
        "cost_per_1k_output_tokens": 0.00079,
    },
}

# --- Prompt ---
# Same prompt for both models so the comparison is fair.
# 2 few-shot examples: one answer, one abstention.
# CAT is used in the few-shot so I removed it from the eval dataset and swapped in CMCSA to avoid leakage.

SYSTEM_PROMPT = """You are a financial question-answering system specialising in SEC 10-K filing analysis.
Your role is to provide accurate, verifiable answers grounded strictly in the provided context.

RULES:
1. Answer ONLY using information explicitly stated in the provided context.
2. Do NOT infer, speculate, or use any external knowledge - even if you know the answer.
3. Preserve numerical precision exactly as stated in the context (e.g. "$1.35 billion", "26,196 employees").
4. Preserve entity names, dates, and financial terms exactly as they appear in the context.

ABSTENTION POLICY:
- If the context does not contain sufficient information to answer the question, answer "INSUFFICIENT_INFORMATION"
- If the context only partially answers the question, answer what IS supported and note what is missing
- When in doubt, prefer abstention over speculation. In financial contexts, a wrong answer is worse than no answer.

CONFIDENCE CALIBRATION:
- 0.9-1.0: Answer is directly and explicitly stated in context with exact match
- 0.7-0.8: Answer is clearly supported but requires minor synthesis across sentences
- 0.5-0.6: Answer is partially supported; some interpretation needed
- 0.1-0.4: Low support; context is tangentially related
- 0.0: No support; abstaining (INSUFFICIENT_INFORMATION)

Respond in this exact JSON format and nothing else:
{
  "answer": "your answer here",
  "confidence": 0.0,
  "reasoning": "1-2 sentences explaining what in the context supports your answer",
  "evidence": "exact quote from context that most directly supports your answer",
  "answer_type": "one of: factual | numerical | entity | descriptive | yes_no | list"
}

EXAMPLE 1 - Answering from context:

Context:
Management assessed the effectiveness of the company's internal control over financial reporting as of December 31, 2023, based on the criteria set forth by the Committee of Sponsoring Organizations of the Treadway Commission (COSO) in Internal Control-Integrated Framework (2013).

Question:
What criteria did Caterpillar Inc. use to assess the effectiveness of its internal control over financial reporting?

{
  "answer": "Caterpillar Inc. used the criteria set forth by the Committee of Sponsoring Organizations of the Treadway Commission (COSO) in Internal Control-Integrated Framework (2013).",
  "confidence": 0.95,
  "reasoning": "The context directly states the criteria used for assessing internal control effectiveness.",
  "evidence": "based on the criteria set forth by the Committee of Sponsoring Organizations of the Treadway Commission (COSO) in Internal Control-Integrated Framework (2013)",
  "answer_type": "factual"
}

EXAMPLE 2 - Abstaining when context is insufficient:

Context:
The company's data centers are located in Virginia, Oregon, and Dublin, Ireland, providing redundant infrastructure for cloud services.

Question:
What was the company's total data center operating cost in 2023?

{
  "answer": "INSUFFICIENT_INFORMATION",
  "confidence": 0.0,
  "reasoning": "The context describes data center locations but does not mention operating costs or any financial figures.",
  "evidence": "",
  "answer_type": "numerical"
}"""

USER_PROMPT_TEMPLATE = """Context:
{context}

Question:
{question}"""

# CoT mode - optional, enabled with --cot flag
# makes the model reason step by step before answering
# costs more tokens (~40-48% more output) but can help on harder questions
USE_COT = False

SYSTEM_PROMPT_COT = """You are a financial question-answering system specialising in SEC 10-K filing analysis.
Your role is to provide accurate, verifiable answers grounded strictly in the provided context.

RULES:
1. Answer ONLY using information explicitly stated in the provided context.
2. Do NOT infer, speculate, or use any external knowledge - even if you know the answer.
3. Preserve numerical precision exactly as stated in the context (e.g. "$1.35 billion", "26,196 employees").
4. Preserve entity names, dates, and financial terms exactly as they appear in the context.

ABSTENTION POLICY:
- If the context does not contain sufficient information to answer the question, answer "INSUFFICIENT_INFORMATION"
- If the context only partially answers the question, answer what IS supported and note what is missing
- When in doubt, prefer abstention over speculation. In financial contexts, a wrong answer is worse than no answer.

REASONING PROCESS:
Before answering, think through these steps:
1. What exactly is the question asking for?
2. What relevant information does the context contain?
3. Does the context fully, partially, or not at all answer the question?
4. If answering, what is the most precise answer supported by the context?

CONFIDENCE CALIBRATION:
- 0.9-1.0: Answer is directly and explicitly stated in context with exact match
- 0.7-0.8: Answer is clearly supported but requires minor synthesis across sentences
- 0.5-0.6: Answer is partially supported; some interpretation needed
- 0.1-0.4: Low support; context is tangentially related
- 0.0: No support; abstaining (INSUFFICIENT_INFORMATION)

First write your reasoning, then respond with the JSON on a new line.
Your reasoning should be 2-4 sentences. Then output this exact JSON format:
{
  "answer": "your answer here",
  "confidence": 0.0,
  "reasoning": "1-2 sentences explaining what in the context supports your answer",
  "evidence": "exact quote from context that most directly supports your answer",
  "answer_type": "one of: factual | numerical | entity | descriptive | yes_no | list"
}

EXAMPLE 1 - Answering from context:

Context:
Management assessed the effectiveness of the company's internal control over financial reporting as of December 31, 2023, based on the criteria set forth by the Committee of Sponsoring Organizations of the Treadway Commission (COSO) in Internal Control-Integrated Framework (2013).

Question:
What criteria did Caterpillar Inc. use to assess the effectiveness of its internal control over financial reporting?

The question asks about the specific criteria used for assessing internal controls. The context directly states that the assessment was based on the COSO Internal Control-Integrated Framework (2013). This is explicitly mentioned, so I can answer with high confidence.

{
  "answer": "Caterpillar Inc. used the criteria set forth by the Committee of Sponsoring Organizations of the Treadway Commission (COSO) in Internal Control-Integrated Framework (2013).",
  "confidence": 0.95,
  "reasoning": "The context directly states the criteria used for assessing internal control effectiveness.",
  "evidence": "based on the criteria set forth by the Committee of Sponsoring Organizations of the Treadway Commission (COSO) in Internal Control-Integrated Framework (2013)",
  "answer_type": "factual"
}

EXAMPLE 2 - Abstaining when context is insufficient:

Context:
The company's data centers are located in Virginia, Oregon, and Dublin, Ireland, providing redundant infrastructure for cloud services.

Question:
What was the company's total data center operating cost in 2023?

The question asks about operating costs. Looking at the context, it only describes data center locations (Virginia, Oregon, Dublin) and their purpose (redundant infrastructure). There are no financial figures, cost data, or monetary amounts mentioned anywhere. I cannot answer this question from the provided context.

{
  "answer": "INSUFFICIENT_INFORMATION",
  "confidence": 0.0,
  "reasoning": "The context describes data center locations but does not mention operating costs or any financial figures.",
  "evidence": "",
  "answer_type": "numerical"
}"""

# --- Eval settings ---
ABSTENTION_STRING = "INSUFFICIENT_INFORMATION"
CONFIDENCE_THRESHOLD = 0.3
MOCK_MODE = False

# Sector mapping for per-industry analysis
# TODO: could load this from a CSV instead of hardcoding
TICKER_TO_SECTOR = {
    "AAPL": "Technology", "AVGO": "Technology", "EA": "Technology",
    "EBAY": "Technology", "GOOGL": "Technology", "IBM": "Technology",
    "INTU": "Technology", "META": "Technology", "NVDA": "Technology",
    "PLTR": "Technology", "HPE": "Technology",
    "AXP": "Finance", "BAC": "Finance", "BRK-A": "Finance",
    "CB": "Finance", "GS": "Finance", "ICE": "Finance",
    "JPM": "Finance", "V": "Finance",
    "AZO": "Retail", "COST": "Retail", "DLTR": "Retail",
    "HD": "Retail", "KR": "Retail", "WMT": "Retail",
    "DVA": "Healthcare", "GILD": "Healthcare", "HUM": "Healthcare",
    "JNJ": "Healthcare", "LLY": "Healthcare",
    "CMG": "Consumer", "GIS": "Consumer", "HSY": "Consumer",
    "KO": "Consumer", "LULU": "Consumer", "NKE": "Consumer",
    "SBUX": "Consumer",
    "ABNB": "Travel & Leisure", "DAL": "Travel & Leisure",
    "HLT": "Travel & Leisure", "LVS": "Travel & Leisure",
    "FDX": "Industrial", "GM": "Automotive", "TSLA": "Automotive",
    "ENPH": "Energy", "AMC": "Entertainment", "HAS": "Entertainment",
    "PTON": "Fitness", "CMCSA": "Media", "EFX": "Credit Reporting",
}
