"""
Predict the segment of a customer using the saved model.

Usage:
    python predict.py --age 30 --income 80 --spending 85
    python predict.py                   # asks for the values interactively
"""

import argparse
import sys

from src import config
from src.model_io import load_artifacts
from src.predictor import InvalidInputError, predict_customer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict a customer's segment.")
    parser.add_argument("--age", type=float, help="Customer age (18-100).")
    parser.add_argument("--income", type=float, help="Annual income in k$ (0-1000).")
    parser.add_argument("--spending", type=float, help="Spending score (1-100).")
    return parser.parse_args(argv)


def ask(prompt: str) -> str:
    return input(f"{prompt}: ").strip()


def main(argv=None) -> int:
    args = parse_args(argv)
    age, income, spending = args.age, args.income, args.spending

    # Ask for anything that was not given on the command line.
    try:
        if age is None:
            age = ask("Age")
        if income is None:
            income = ask("Annual income (k$)")
        if spending is None:
            spending = ask("Spending score (1-100)")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return 1

    try:
        model, scaler, metadata = load_artifacts(config.MODELS_DIR)
        result = predict_customer(age, income, spending, model, scaler, metadata)
    except (FileNotFoundError, RuntimeError, InvalidInputError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nCluster : {result['cluster']}")
    print(f"Segment : {result['segment']}")
    print(f"Profile : {result['description']}")
    print(f"Action  : {result['strategy']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
