# task4.py
import json
import argparse
from tqdm import tqdm
import torch
from generate_task2_smc import load_counts_and_reward, load_model, smc_for_prompt


def rarity_boost_weight(tokens, alpha=1.0):
    """Compute token rarity score: boost rare tokens."""
    # simple rarity: inverse frequency
    from collections import Counter
    counts = Counter(tokens)
    total = sum(counts.values())
    return sum((1 / (counts[t] / total + 1e-6)) ** alpha for t in tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts-dir", type=str, required=True)
    parser.add_argument("--A", type=int, default=20)
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--hf-token", type=str, default=None)
    parser.add_argument("--method", type=str, choices=["rarity_boost"], default="rarity_boost")
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    # Load reward calculator
    reward_calc = load_counts_and_reward(args.counts_dir)

    # Load model
    tokenizer, model, eos_id = load_model("meta-llama/Meta-Llama-3-8B-Instruct", args.hf_token, args.device)

    # Load prompts
    with open("data/test_prompts.jsonl") as f:
        prompts = [json.loads(line)["prefix"] for line in f]

    output_lines = []

    for i, prompt in enumerate(tqdm(prompts, desc="[Task 4] Sampling prompts")):
        result = smc_for_prompt(
            tokenizer,
            model,
            reward_calc,
            prefix=prompt,
            N=args.B,
            max_new_tokens=args.A,
            eos_id=eos_id,
            beta=args.beta,
            k=10,
        )

        # Apply rarity boost if requested
        if args.method == "rarity_boost":
            for s in result["samples"]:
                cont_tokens = tokenizer.encode(s["text"], add_special_tokens=False)
                boost = rarity_boost_weight(cont_tokens, args.alpha)
                s["weight"] *= boost

            # Re-normalize
            total_w = sum(s["weight"] for s in result["samples"])
            for s in result["samples"]:
                s["weight"] = s["weight"] / total_w if total_w > 0 else 1.0 / len(result["samples"])

        output_lines.append({
            "prompt": prompt,
            "samples": result["samples"],
            "normalized_weights": [s["weight"] for s in result["samples"]],
        })

    # Write JSONL
    with open(args.out, "w") as f:
        for line in output_lines:
            f.write(json.dumps(line) + "\n")

    print(f"[Task 4] Completed sampling for {len(prompts)} prompts. Output saved to {args.out}")


if __name__ == "__main__":
    main()
