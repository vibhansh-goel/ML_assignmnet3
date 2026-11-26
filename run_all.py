import argparse
import json

from src.config import LOGS_DIR, SEED, ensure_dirs, seed_everything
from src.data import get_or_create_split
from src.q1 import run_q1
from src.q2 import run_q2
from src.q3 import run_q3
from src.q4 import run_q4


def main():
    parser = argparse.ArgumentParser(description="Run ML Assignment 3 pipeline.")
    parser.add_argument("--questions", nargs="+", default=["1", "2", "3", "4"], choices=["1", "2", "3", "4"])
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    ensure_dirs()
    seed_everything(SEED)
    tr_idx, va_idx = get_or_create_split(SEED)
    print(f"Seed={SEED} | Train={len(tr_idx)} | Val={len(va_idx)}")

    summary = {}
    if "1" in args.questions:
        print("Running Q1...")
        summary["q1"] = run_q1(epochs=args.epochs)
    if "2" in args.questions:
        print("Running Q2...")
        summary["q2"] = run_q2(epochs=args.epochs)
    if "3" in args.questions:
        print("Running Q3...")
        summary["q3"] = run_q3(epochs=args.epochs)
    if "4" in args.questions:
        print("Running Q4...")
        summary["q4"] = run_q4()

    with open(LOGS_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Done. Logs saved to artifacts/logs and plots saved to artifacts/figures.")


if __name__ == "__main__":
    main()