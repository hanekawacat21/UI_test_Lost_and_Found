"""Run the five-mode ablation study on the project dataset.

Usage (from the repo root):  python main.py
"""
import sys
from pathlib import Path

from src.evaluator import run_ablation_study
from src.loader import load_ground_truth, load_reports, load_rules, load_stopwords

DATA = Path(__file__).parent / "data"
REQUIRED = ["reports.csv", "ground_truth.csv", "rules.json", "stopwords.txt"]


def main() -> None:
    missing = [name for name in REQUIRED if not (DATA / name).exists()]
    if missing:
        sys.exit(f"Missing data files in {DATA}: {', '.join(missing)}")

    lost, found = load_reports(str(DATA / "reports.csv"))
    rules = load_rules(str(DATA / "rules.json"))
    stopwords = load_stopwords(str(DATA / "stopwords.txt"))
    truth = load_ground_truth(str(DATA / "ground_truth.csv"))

    print(f"Loaded {len(lost)} lost, {len(found)} found, {len(rules)} rules, "
          f"{len(truth)} labeled queries")
    print("(expected with the current dataset: 14, 25, 30, 12)\n")

    results = run_ablation_study(lost, found, rules, stopwords, truth)

    print(f"{'Mode':50s} {'Top-1':>6} {'Top-3':>6} {'MRR':>6} {'Trace':>6}")
    for number, (mode, m) in enumerate(results.items(), start=1):
        trace = "N/A" if number <= 3 else f"{m['Trace Accuracy']:.3f}"
        print(f"{mode:50s} {m['Top-1 Accuracy']:6.3f} {m['Top-3 Accuracy']:6.3f} "
              f"{m['MRR']:6.3f} {trace:>6}")

    print("\nExpected Mode 5 (Full System): Top-1 0.833, Top-3 0.833, MRR 0.833, Trace 1.000")


if __name__ == "__main__":
    main()
