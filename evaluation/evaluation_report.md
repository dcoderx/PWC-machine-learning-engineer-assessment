# Evaluation Report - Financial QA Pipeline

**Models compared:** gpt-4o vs llama-3-70b
**Samples:** 50

## Performance Summary

| Metric | gpt-4o | llama-3-70b |
|--------|------|------|
| Token F1 | 0.6698 | 0.7448 |
| ROUGE-L | 0.6436 | 0.7083 |
| Exact Match | 0.2245 | 0.3542 |
| Semantic Similarity | 0.8037 | 0.8462 |
| Grounding Rate | 100.0% | 100.0% |
| Abstention Rate | 2.0% | 4.0% |
| Avg Confidence | 0.9150 | 0.9260 |
| Avg Latency | 1705ms | 3454ms |
| Total Cost | $0.1537 | $0.0284 |

## Key Findings

1. llama-3-70b achieves higher Token F1 (0.745 vs 0.670), indicating slightly better answer quality.
2. gpt-4o is 2.0x faster (1705ms vs 3454ms avg latency).
3. llama-3-70b is significantly cheaper ($0.0284 vs $0.1537 for 50 samples).
4. Largest performance gap is on yes_no questions: llama-3-70b leads by 0.846 F1 points.

## Sector Analysis: gpt-4o

| Sector | Count | Avg F1 | Avg ROUGE-L | Avg Confidence |
|--------|-------|--------|-------------|----------------|
| Automotive | 2 | 0.5593 | 0.5407 | 0.8750 |
| Consumer | 7 | 0.5825 | 0.5628 | 0.9357 |
| Credit Reporting | 1 | 0.7647 | 0.7647 | 0.9500 |
| Energy | 1 | 0.6897 | 0.6897 | 0.9000 |
| Entertainment | 2 | 0.7935 | 0.6848 | 0.9500 |
| Finance | 8 | 0.6477 | 0.5859 | 0.9312 |
| Fitness | 1 | 0.8000 | 0.7636 | 0.9500 |
| Healthcare | 5 | 0.7059 | 0.6837 | 0.9500 |
| Industrial | 1 | 1.0000 | 1.0000 | 0.9500 |
| Media | 1 | 1.0000 | 1.0000 | 0.9500 |
| Retail | 6 | 0.6786 | 0.6786 | 0.9167 |
| Technology | 11 | 0.6682 | 0.6593 | 0.9409 |
| Travel & Leisure | 3 | 0.5491 | 0.4996 | 0.9333 |

**Best:** Industrial (F1: 1.0000)
**Worst:** Travel & Leisure (F1: 0.5491)

## Sector Analysis: llama-3-70b

| Sector | Count | Avg F1 | Avg ROUGE-L | Avg Confidence |
|--------|-------|--------|-------------|----------------|
| Automotive | 1 | 0.2667 | 0.2667 | 1.0000 |
| Consumer | 7 | 0.7509 | 0.7398 | 0.9714 |
| Credit Reporting | 1 | 0.6667 | 0.6667 | 1.0000 |
| Energy | 1 | 0.6957 | 0.6957 | 0.9500 |
| Entertainment | 2 | 0.7990 | 0.6959 | 0.9500 |
| Finance | 8 | 0.6993 | 0.6409 | 0.9625 |
| Fitness | 1 | 0.8627 | 0.8235 | 0.9500 |
| Healthcare | 5 | 0.7810 | 0.7334 | 0.9500 |
| Industrial | 1 | 0.8333 | 0.6111 | 1.0000 |
| Media | 1 | 1.0000 | 1.0000 | 1.0000 |
| Retail | 6 | 0.7904 | 0.7904 | 0.9583 |
| Technology | 11 | 0.7931 | 0.7679 | 0.9727 |
| Travel & Leisure | 3 | 0.5359 | 0.4601 | 0.9333 |

**Best:** Media (F1: 1.0000)
**Worst:** Automotive (F1: 0.2667)

## Error Analysis: gpt-4o

**Ungrounded evidence:** 0
**Overconfident errors (conf >0.8, F1 <0.5):** 15

### Worst samples

- **HD** (F1: 0.000, conf: 0.80)
  - Q: By how much did the company increase its quarterly cash dividend in February 2023?
  - Predicted: $0.19 per share...
  - Reference: 10%...
- **LULU** (F1: 0.154, conf: 0.90)
  - Q: What is the current outstanding amount on the company's Americas credit facility as of January 28, 2
  - Predicted: $6.3 million...
  - Reference: As of January 28, 2024, the company had no borrowings outstanding, aside from letters of credit tota...
- **CMG** (F1: 0.154, conf: 0.95)
  - Q: Did we make any purchases from Vebu in the year 2021?
  - Predicted: No, there were no purchases made from Vebu in the year 2021....
  - Reference: No...

## Error Analysis: llama-3-70b

**Ungrounded evidence:** 0
**Overconfident errors (conf >0.8, F1 <0.5):** 10

### Worst samples

- **LULU** (F1: 0.154, conf: 0.95)
  - Q: What is the current outstanding amount on the company's Americas credit facility as of January 28, 2
  - Predicted: $6.3 million...
  - Reference: As of January 28, 2024, the company had no borrowings outstanding, aside from letters of credit tota...
- **AXP** (F1: 0.171, conf: 0.95)
  - Q: What factors could affect the accuracy of forward-looking statements in financial disclosures?
  - Predicted: Macroeconomic conditions, changes in interest rates, effects of inflation, labor shortages and strik...
  - Reference: The accuracy of forward-looking statements in financial disclosures can be affected by unforeseen ec...
- **META** (F1: 0.235, conf: 1.00)
  - Q: What was the total net uncertain tax positions as of December 31, 2023?
  - Predicted: $6.95 billion...
  - Reference: As of December 31, 2023, the company had net uncertain tax positions totaling $6.95 billion....

## Recommendation

**Accuracy leader:** llama-3-70b
**Cost leader:** llama-3-70b
**Speed leader:** gpt-4o

**llama-3-70b** is recommended for production. It leads on both accuracy (F1: 0.745 vs 0.670) and cost ($0.0284 vs $0.1537). gpt-4o is faster (1705ms vs 3454ms), but for batch processing of 10-K filings this latency gap isn't a dealbreaker. The open-source model also has data privacy advantages for sensitive filings.