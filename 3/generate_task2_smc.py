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


def cal_intermediate_target_dist(reward_calc: FastRewardCalculator, tokenizer, full_ids: List[int]) -> float:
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
    # Convert ids -> token strings (keeps tokenization used for trigram counts)
    # tokenizer.convert_ids_to_tokens returns list of token strings for the ids
    tokens = tokenizer.convert_ids_to_tokens(full_ids, skip_special_tokens=False)

    # If fewer than 3 tokens -> no trigram reward
    if len(tokens) < 3:
        return 0.0

    # Calculate cumulative (unnormalized) reward for full sequence and previous prefix.
    # FastRewardCalculator.calculate_reward_tokens supports normalize=False to get total sum.
    full_reward = reward_calc.calculate_reward_tokens(tokens, normalize=False)

    prev_tokens = tokens[:-1]
    prev_reward = reward_calc.calculate_reward_tokens(prev_tokens, normalize=False) if len(prev_tokens) >= 3 else 0.0

    delta = full_reward - prev_reward
    # In theory delta should be >= 0 (since we use negative log probs for trigram rarity),
    # but numeric issues could cause tiny negatives — clamp to zero.
    if delta < 0.0 and delta > -1e-12:
        delta = 0.0
    return float(max(0.0, delta))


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

    # Tokenize prefix once
    inputs = tokenizer(prefix, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"][0].tolist()  # list of ints (prompt)

    # Initialize particles: each particle stores its token-id list and its (unnormalized) weight
    particles = []
    for _ in range(N):
        particles.append({
            "ids": list(input_ids),  # copy
            "weight": 1.0,
            "finished": False,       # True if EOS already sampled
        })

    # A tiny epsilon to avoid division by zero if model returns zero probability (shouldn't happen)
    prob_eps = 1e-12

    # For each time step (generate one token per particle per step)
    for step in range(1, max_new_tokens + 1):
        # For every particle, sample a token (unless finished), update weight
        for p in particles:
            if p["finished"]:
                # If already finished, do not extend; weight remains unchanged.
                continue

            # Prepare input tensor for this particle
            cur_ids = torch.tensor(p["ids"], dtype=torch.long, device=device).unsqueeze(0)  # (1, L)
            outputs = model(input_ids=cur_ids)
            logits = outputs.logits  # shape (1, L, V)
            last_logits = logits[0, -1, :]  # (V,)

            # compute full-model probabilities (softmax over logits)
            # for numerical stability use logits - max
            logits_max = last_logits.max()
            exp_logits = (last_logits - logits_max).exp()
            full_probs = exp_logits / exp_logits.sum()

            # Get full probability vector on CPU for indexing later
            full_probs_cpu = full_probs.detach().cpu()

            # Top-k proposal indices & probs
            topk_k = min(k, full_probs.shape[0])
            topk_vals, topk_indices = torch.topk(full_probs, topk_k)

            # Renormalize top-k to form proposal distribution q(·)
            topk_vals = topk_vals.detach()
            if topk_vals.sum() <= 0.0:
                # Edge case: all zeros (shouldn't happen) — fallback to uniform over topk_indices
                topk_probs = torch.ones_like(topk_vals) / float(topk_vals.numel())
            else:
                topk_probs = topk_vals / topk_vals.sum()

            # Sample from proposal (top-k) — returns index in [0, topk_k-1]
            sampled_idx_in_topk = torch.multinomial(topk_probs, num_samples=1).item()
            sampled_token = int(topk_indices[sampled_idx_in_topk].item())

            # Append sampled token to particle ids
            p["ids"].append(sampled_token)

            # Compute ΔR_t for this particle (prompt + generated so far)
            # cal_intermediate_target_dist expects a list of ints (full ids)
            delta_R = cal_intermediate_target_dist(reward_calc, tokenizer, p["ids"])

            # Full model probability for sampled token (use full_probs before top-k renorm)
            full_p_tok = float(full_probs_cpu[sampled_token].item())
            if full_p_tok <= 0.0:
                full_p_tok = prob_eps

            # Incremental importance weight factor:
            # exp(beta * delta_R) / P_llama(xt | history)
            incr = math.exp(beta * float(delta_R)) / full_p_tok

            # Update particle's unnormalized weight
            p["weight"] = float(p["weight"] * incr)

            # If sampled token is EOS, mark finished
            if (eos_id >= 0) and (sampled_token == eos_id):
                p["finished"] = True

        # After updating all particles at this timestep, possibly resample if not final step
        if step < max_new_tokens:
            # Compute total weight
            weights = torch.tensor([p["weight"] for p in particles], dtype=torch.double)
            weight_sum = float(weights.sum().item())

            if weight_sum <= 0.0 or not torch.isfinite(weights).all():
                # Degenerate case: reset to uniform weights and continue
                indices = torch.randint(low=0, high=max(1, N), size=(N,))
            else:
                probs = (weights / weight_sum).to(torch.double)
                # Multinomial sampling with replacement using accumulated weights (categorical)
                # torch.multinomial expects float tensor and returns indices
                indices = torch.multinomial(probs, num_samples=N, replacement=True)

            # Resample particle set
            new_particles = []
            for idx in indices.tolist():
                # deep-copy the chosen particle state (ids). Reset weight to 1.0 for next step.
                chosen = particles[int(idx)]
                new_particles.append({
                    "ids": list(chosen["ids"]),  # copy token ids
                    "weight": 1.0,               # reset after resampling
                    "finished": bool(chosen.get("finished", False)),
                })
            particles = new_particles

    # After Tmax steps, prepare outputs. Compute normalized weights from the unnormalized weights.
    final_weights = [float(p["weight"]) for p in particles]
    total_w = sum(final_weights)
    if total_w <= 0.0 or not math.isfinite(total_w):
        # If degenerate, set uniform normalized weights
        normalized = [1.0 / N for _ in final_weights]
    else:
        normalized = [float(w / total_w) for w in final_weights]

    # Decode particle texts (exclude prompt: return only continuation text)
    # We must decode the continuation tokens (tokens after the original prompt length)
    prompt_len = len(input_ids)
    samples_out = []
    for p, w in zip(particles, final_weights):
        cont_ids = p["ids"][prompt_len:]
        # Use tokenizer.decode on the continuation ids. If empty, decode to empty string.
        if len(cont_ids) == 0:
            cont_text = ""
        else:
            cont_text = tokenizer.decode(cont_ids, skip_special_tokens=True).strip()
        samples_out.append({"text": cont_text, "weight": float(w)})

    return {"samples": samples_out, "normalized_weights": normalized}
