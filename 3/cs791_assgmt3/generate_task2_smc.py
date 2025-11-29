# generate_task2_smc.py
"""Task 2 — Sequential Monte Carlo (SMC) helpers.
"""
from __future__ import annotations
import os
import math
import torch
from typing import Dict, List, Tuple, Any
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from api import FastRewardCalculator


def load_counts_and_reward(counts_dir: str, epsilon: float = 1e-9) -> FastRewardCalculator:
    """Initialize trigram-based reward calculator for Sequential Importance Sampling.

    Args:
        counts_dir: Directory path containing ngrams data with trigram_probs.pkl cache
        epsilon: Smoothing parameter - minimum probability for unseen trigrams (prevents log(0))

    Returns:
        FastRewardCalculator: Configured calculator for computing R(x) rewards
    """
    cache_file = os.path.join(counts_dir, "trigram_probs.pkl")
    return FastRewardCalculator(cache_file, epsilon=epsilon)


def load_model(model_name: str, hf_token: str, device: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM, int]:
    """Load and configure Hugging Face model components for Sequential Importance Sampling.

    Args:
        model_name: Hugging Face model repository ID (e.g., "meta-llama/Meta-Llama-3-8B-Instruct")
        hf_token: Authentication token for accessing gated models
        device: Target device for model placement ("cuda:0", "cpu", etc.)

    Returns:
        Tuple containing:
            - tokenizer: Configured AutoTokenizer with proper padding token
            - model: AutoModelForCausalLM in evaluation mode on target device
            - eos_id: End-of-sequence token ID for generation termination
    """
    # use new `token` kwarg to avoid transformers FutureWarning
    use_auth = hf_token if hf_token else None
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=use_auth, trust_remote_code=True)

    # Ensure tokenizer has an eos token; try reasonable fallbacks
    if tokenizer.eos_token is None:
        if tokenizer.sep_token is not None:
            tokenizer.eos_token = tokenizer.sep_token
        elif "" in tokenizer.get_vocab():
            tokenizer.eos_token = ""
        else:
            # Best-effort: last id
            tokenizer.eos_token = tokenizer.convert_ids_to_tokens(len(tokenizer) - 1)

    model = AutoModelForCausalLM.from_pretrained(model_name, token=use_auth, trust_remote_code=True)
    model.eval()

    # Move model to device (fallback to cpu on error)
    try:
        model.to(device)
    except Exception:
        model.to("cpu")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        eos_id = tokenizer.sep_token_id or -1

    return tokenizer, model, eos_id


def cal_intermediate_target_dist(reward_calc: FastRewardCalculator, tokenizer, beta: float, full_ids: List[int]) -> float:
    """
    Args:
        reward_calc: FastRewardCalculator (token_lm.logp available).
        tokenizer: for ids→tokens conversion.
        full_ids: current full context ids (prompt + generated so far).

    Returns:
        float ΔR_t ≥ 0.
    """
    """
    Compute cumulative reward R(x_1:t) for the sequence and return exp(β*ΔR_t).
    Here, ΔR_t = R(x_1:t) - R(x_1:t-1), but SMC often just uses cumulative R for weighting.
    """
    tokens = tokenizer.convert_ids_to_tokens(full_ids, skip_special_tokens=False)

    if len(tokens) < 3:
        delta_R = 0.0
    else:
        full_reward = reward_calc.calculate_reward_tokens(tokens, normalize=False)
        prev_tokens = tokens[:-1]
        prev_reward = reward_calc.calculate_reward_tokens(prev_tokens, normalize=False) if len(prev_tokens) >= 3 else 0.0
        delta_R = full_reward - prev_reward  # no clipping

    return float(math.exp(beta * delta_R))


@torch.no_grad()
def smc_for_prompt(
    tokenizer: Any,
    model: Any,
    reward_calc: Any,
    *,
    prefix: str,
    N: int,
    max_new_tokens: int,
    eos_id: int,
    beta: float,
    k: int,
) -> Dict:
    """
    Inputs:
      tokenizer, model: HF components from load_model.
      reward_calc: FastRewardCalculator.
      prefix: full prompt string fed to the model (instruction + space + prefix).
      N: number of particles.
      max_new_tokens: continuation budget.
      eos_id: stopping id.
      beta: reward scale.
      k: top-k for proposal.

    Outputs:
      {
        "samples": [ {"text": str, "weight": float}, ... ],
        "normalized_weights": [float, ...]
      }
    """
    device = next(model.parameters()).device
    inputs = tokenizer(prefix, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"][0].tolist()

    particles = []
    for _ in range(N):
        particles.append({
            "ids": list(input_ids),
            "log_weight": 0.0,  # log-space weight
            "finished": False,
        })

    for step in range(1, max_new_tokens + 1):
        for p in particles:
            if p["finished"]:
                continue

            cur_ids = torch.tensor(p["ids"], dtype=torch.long, device=device).unsqueeze(0)
            outputs = model(input_ids=cur_ids)
            logits = outputs.logits[0, -1, :]
            logits = logits - logits.max()  # for numerical stability
            probs = logits.exp()
            probs /= probs.sum()

            topk_k = min(k, probs.shape[0])
            topk_vals, topk_indices = torch.topk(probs, topk_k)
            topk_probs = topk_vals / topk_vals.sum()
            sampled_idx_in_topk = torch.multinomial(topk_probs, num_samples=1).item()
            sampled_token = int(topk_indices[sampled_idx_in_topk].item())
            p["ids"].append(sampled_token)

            delta_R = cal_intermediate_target_dist(reward_calc, tokenizer, beta, p["ids"])
            # log-space update
            p["log_weight"] += beta * delta_R

            if (eos_id >= 0) and (sampled_token == eos_id):
                p["finished"] = True

        # Resampling
        if step < max_new_tokens:
            log_weights = torch.tensor([p["log_weight"] for p in particles], dtype=torch.double)
            max_log_w = log_weights.max()
            stable_weights = (log_weights - max_log_w).exp()
            total = stable_weights.sum()
            if total.item() <= 0.0 or not torch.isfinite(stable_weights).all():
                indices = torch.randint(0, N, (N,))
            else:
                probs = stable_weights / total
                indices = torch.multinomial(probs, num_samples=N, replacement=True)

            new_particles = []
            for idx in indices.tolist():
                chosen = particles[int(idx)]
                new_particles.append({
                    "ids": list(chosen["ids"]),
                    "log_weight": 0.0,  # reset after resampling
                    "finished": bool(chosen.get("finished", False)),
                })
            particles = new_particles

    # Compute final normalized weights in log-space
    log_weights = torch.tensor([p["log_weight"] for p in particles], dtype=torch.double)
    max_log_w = log_weights.max()
    stable_weights = (log_weights - max_log_w).exp()
    total_w = stable_weights.sum().item()
    normalized = (stable_weights / total_w).tolist()

    prompt_len = len(input_ids)
    samples_out = []
    for p, w in zip(particles, stable_weights.tolist()):
        cont_ids = p["ids"][prompt_len:]
        cont_text = tokenizer.decode(cont_ids, skip_special_tokens=True).strip() if cont_ids else ""
        samples_out.append({"text": cont_text, "weight": w})

    return {"samples": samples_out, "normalized_weights": normalized}
