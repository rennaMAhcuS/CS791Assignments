#!/usr/bin/env python3
"""
Plot weight distribution histogram for Task 2 (Sequential Monte Carlo).

Usage:
    python plot_task2.py --beta 5

Expected input file:
    data/outputs_task2_SMC_beta_5.jsonl

Output:
    task2_histogram_beta_5.jpg
"""

import argparse
import json
import os
import matplotlib.pyplot as plt


def load_jsonl(path):
    """Load a JSONL file (one JSON object per line)."""
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def extract_weights(data):
    """Extract all normalized weights from Task 2 output JSONL."""
    all_weights = []
    for row in data:
        continuations = row.get("continuations", [])
        for cont in continuations:
            weights = cont.get("normalized_weights", [])
            all_weights.extend(weights)
    return all_weights


def plot_histogram(weights, beta_str):
    """Plot and save histogram of normalized weights."""
    plt.figure(figsize=(8, 5))
    plt.hist(weights, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    plt.title(f"Task 2 SMC Weight Distribution (β={beta_str})", fontsize=14)
    plt.xlabel("Normalized Weight", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_path = f"task2_histogram_beta_{beta_str}.jpg"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Task 2] Histogram saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Task 2 SMC weight distribution histogram.")
    parser.add_argument("--beta", required=True, type=int, help="Beta value used in SMC (e.g., 5.0)")
    args = parser.parse_args()

    # Format beta as integer-like string (e.g., 5.0 -> '5', 2.5 -> '25')
    beta_str = str(int(str(args.beta)))
    in_path = f"data/outputs_task2_SMC_beta_{beta_str}.jsonl"

    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Input file not found: {in_path}")

    print(f"[Task 2] Loading SMC output from: {in_path}")
    data = load_jsonl(in_path)
    weights = extract_weights(data)
    print(f"[Task 2] Collected {len(weights)} weights for β={args.beta}")

    plot_histogram(weights, beta_str)


if __name__ == "__main__":
    main()
