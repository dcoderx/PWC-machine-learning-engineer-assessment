"""
main.py: runs the full pipeline for both models or just one.

Usage:
    python main.py
    python main.py --model gpt-4o
    python main.py --cot
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
from config import MODELS, OUTPUTS_DIR, EVALUATION_DIR
from pipeline import run_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Financial QA Pipeline")
    parser.add_argument("--model", type=str, choices=list(MODELS.keys()), default=None,
                        help="Run a specific model only")
    parser.add_argument("--cot", action="store_true", default=False,
                        help="Enable chain-of-thought prompting")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.cot:
        config.USE_COT = True
        print("Chain-of-thought prompting enabled.\n")

    # make sure output dirs exist
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    model_keys = [args.model] if args.model else list(MODELS.keys())

    print("=" * 60)
    print("Financial QA Pipeline")
    print("=" * 60)
    print(f"Models to run: {', '.join(model_keys)}\n")

    for model_key in model_keys:
        run_pipeline(model_key)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)
    print(f"\nPrediction files saved to: {OUTPUTS_DIR}/")
    for model_key in model_keys:
        print(f"  - predictions_{model_key.replace('-', '_')}.jsonl")
    print(f"\nNext step: python evaluate.py")


if __name__ == "__main__":
    main()
