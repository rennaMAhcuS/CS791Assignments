# generate_task4_bonus.py
"""
Task 4 (Bonus) — Experimental sampling strategies.

This file provides a small suite of alternative sampling mechanisms that modify only the
sampling / proposal / twist components while keeping the evaluation harness unchanged.

Implemented methods:
  - adaptive_topk: adapt k per step based on recent ΔR (encourage exploration when ΔR high)
  - rarity_boost: tilt the proposal toward tokens with high trigram rarity (using token_lm.logp)
  - tsmc_like: lightweight twist multiplier based on normalized ΔR (heuristic twist)

All functions use log-space weights and return:
    { "samples": [ {"text": str, "weight": float}, ... ],
      "normalized_weights": [float, ...] }

Design constraints (kept intentionally conservative):
  - No model weights are trained.
  - Only the sampling/twist logic is modified.
  - Tokenization, prompts, seeds, and model are unchanged.
  - Uses reward_calc.token_lm.logp(...) for trigram-based rarity when needed.

Usage:
    from generate_task4_bonus import bonus_sample_for_prompt

    out = bonus_sample_for_prompt(
        tokenizer, model, reward_calc,
        prefix=full_prompt, N=16, max_new_tokens=50, eos_id=eos_id,
        beta=5.0, base_k=10, method="rarity_boost", device="cuda:0",
        method_kwargs={"alpha": 1.0}
    )
"""
from __future__ import annotations
import math
import copy
import torch
from typing import Any, Dict, List, Tuple, Optional

# Reuse FastRewardCalculator from api.py
from api import FastRewardCalculator

# ---------------------------
# Utilities
# ---------------------------


def _ids_to_tokens_safe(tokenizer, ids: List[int]) -> List[str]:
    """Convert ids to token strings (robust wrapper)."""
    return tokenizer.convert_ids_to_tokens(ids, skip_special_tokens=False)


def _compute_delta_R(reward_calc: FastRewardCalculator, tokenizer, ids: List[int]) -> float:
    """
    Compute ΔR_t = R(x1:t) - R(x1:t-1) using unnormalized sums from reward_calc.
    Returns plain float (not exponentiated).
    """
    tokens = _ids_to_tokens_safe(tokenizer, ids)
    if len(tokens) < 3:
        return 0.0
    full = reward_calc.calculate_reward_tokens(tokens, normalize=False)
    prev = reward_calc.calculate_reward_tokens(tokens[:-1], normalize=False) if len(tokens) - 1 >= 3 else 0.0
    return float(full - prev)


# ---------------------------
# Sampling strategies
# ---------------------------

def _adaptive_topk_step(probs: torch.Tensor, step: int, base_k: int, recent_delta: float, adapt_factor: float = 2.0) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Pick a dynamic top-k based on recent_delta (ΔR_t):
      - if recent_delta is high -> increase k (explore)
      - if recent_delta is low  -> decrease k (exploit)
    Returns (topk_vals, topk_indices, chosen_k)
    """
    V = probs.shape[0]
    # heuristic: map recent_delta to a multiplier in [1/adapt_factor, adapt_factor]
    # clamp recent_delta to avoid extreme swings
    clamp = max(min(recent_delta, 5.0), -5.0)
    multiplier = 1.0 + (clamp / 5.0) * (adapt_factor - 1.0)  # when clamp=5 => adapt_factor, clamp=-5 => 2-adapt_factor? limited
    # ensure k at least 2
    chosen_k = min(max(2, int(round(base_k * multiplier))), V)
    topk_vals, topk_indices = torch.topk(probs, chosen_k)
    return topk_vals, topk_indices, chosen_k


def _rarity_tilt_topk(probs: torch.Tensor, topk_indices: torch.Tensor, token_lm, prev_two_tokens: Tuple[str, str], alpha: float) -> torch.Tensor:
    """
    Tilt the proposal for the top-k candidates by their trigram rarity score computed from token_lm.logp.
    token_lm.logp expects (t1, t2, t3) strings. We compute rarity = -log ptri(t3 | t1,t2).
    The proposal probs for topk are multiplied by exp(alpha * rarity) and renormalized.
    """
    # get candidate tokens as ints (topk_indices)
    topk_tokens = topk_indices.tolist()
    # build rarity scores
    rarity_scores = []
    t1, t2 = prev_two_tokens
    for tok_id in topk_tokens:
        # token string
        t3 = token_lm._tri.get  # placeholder access check (we don't use it directly)
        # convert id -> token string (we'll require caller pass tokenizer or prev_two_tokens as strings)
        # here we assume prev_two_tokens are strings and token_lm.logp(t1,t2,t3) works
        # BUT we need token string for token id; caller will pass token string via tokenizer outside.
        # To keep this function generic, we will expect token_lm.logp_string callable passed via token_lm_wrapper
        rarity_scores.append(0.0)  # placeholder (should be filled by wrapper in caller)
    # NOTE: actual rarity scoring is performed in caller where tokenizer is available, so here we return placeholder.
    return torch.tensor(rarity_scores, dtype=probs.dtype)


# ---------------------------
# Main bonus entry
# ---------------------------

@torch.no_grad()
def bonus_sample_for_prompt(
    tokenizer: Any,
    model: Any,
    reward_calc: FastRewardCalculator,
    *,
    prefix: str,
    N: int,
    max_new_tokens: int,
    eos_id: int,
    beta: float,
    base_k: int = 10,
    method: str = "rarity_boost",
    device: Optional[str] = None,
    method_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict:
    """
    Experimental sampling wrapper for Task 4 (Bonus).

    Args:
      - tokenizer, model, reward_calc: same as Task 2 (load_model, load_counts_and_reward)
      - prefix: full prompt (instruction + prefix)
      - N: number of particles (particles sampling still used to produce outputs)
      - max_new_tokens: max continuation length
      - eos_id: end-of-sequence id
      - beta: reward scaling (used for weighting, same as Task 2)
      - base_k: baseline top-k for proposals
      - method: one of {"adaptive_topk", "rarity_boost", "tsmc_like"}
      - device: device string; if None, infer from model
      - method_kwargs: method-specific kwargs (alpha, gamma, adapt_factor, etc.)

    Returns:
      As Task 2: {"samples": [...], "normalized_weights": [...]}
    """
    if method_kwargs is None:
        method_kwargs = {}

    if device is None:
        device = next(model.parameters()).device

    # tokenize prompt once
    inputs = tokenizer(prefix, return_tensors="pt").to(device)
    prompt_ids = inputs["input_ids"][0].tolist()
    prompt_len = len(prompt_ids)

    # initialize particles (log-space weights)
    particles = [{"ids": list(prompt_ids), "log_weight": 0.0, "finished": False} for _ in range(N)]

    # small eps for numeric safety
    eps = 1e-12

    # keep a short history of last ΔR for adaptive method
    recent_delta = 0.0

    for step in range(1, max_new_tokens + 1):
        # generate one token per particle
        for p in particles:
            if p["finished"]:
                continue

            cur_ids = torch.tensor(p["ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = model(input_ids=cur_ids)
            logits = out.logits[0, -1, :]
            logits = logits - logits.max()  # stability
            probs = logits.exp()
            probs = probs / (probs.sum() + eps)

            # default topk
            topk_k = min(base_k, probs.shape[0])
            topk_vals, topk_indices = torch.topk(probs, topk_k)

            # method-specific proposal modification
            if method == "adaptive_topk":
                adapt_factor = float(method_kwargs.get("adapt_factor", 2.0))
                # use recent_delta to adapt
                tk_vals, tk_idx, chosen_k = _adaptive_topk_step(probs, step, base_k, recent_delta, adapt_factor=adapt_factor)
                topk_vals, topk_indices = tk_vals, tk_idx

            elif method == "rarity_boost":
                # tilt topk by trigram rarity from reward_calc.token_lm.logp
                alpha = float(method_kwargs.get("alpha", 1.0))
                # Need previous two tokens as strings for trigram logp if available; if not, fallback to empty tokens
                prev_tokens = ["", ""]
                if len(p["ids"]) >= 2:
                    prev_tokens = [_ids_to_tokens_safe(tokenizer, [p["ids"][-2]])[0], _ids_to_tokens_safe(tokenizer, [p["ids"][-1]])[0]]
                # compute rarity = -log ptri(t3 | t1, t2) for each candidate token
                rarity_list = []
                for idx in topk_indices.tolist():
                    t3 = tokenizer.convert_ids_to_tokens([idx], skip_special_tokens=False)[0]
                    # call token_lm.logp(t1, t2, t3)
                    logp_tri = reward_calc.token_lm.logp(prev_tokens[0], prev_tokens[1], t3)
                    rarity = -float(logp_tri)
                    rarity_list.append(rarity)
                rarity_tensor = torch.tensor(rarity_list, dtype=topk_vals.dtype, device=topk_vals.device)
                # tilt: multiply topk_vals by exp(alpha * rarity) then renormalize
                tilt = (alpha * rarity_tensor).exp()
                topk_vals = topk_vals * tilt
                if topk_vals.sum() <= 0.0:
                    topk_probs = torch.ones_like(topk_vals) / float(topk_vals.numel())
                else:
                    topk_probs = topk_vals / topk_vals.sum()
                # sample from tilted topk
                sampled_idx_in_topk = torch.multinomial(topk_probs, num_samples=1).item()
                sampled_token = int(topk_indices[sampled_idx_in_topk].item())
                p["ids"].append(sampled_token)

                # compute delta_R and update log_weight (same SMC log-space update)
                delta_R = _compute_delta_R(reward_calc, tokenizer, p["ids"])
                # store recent delta for adaptive method globally (simple moving average)
                recent_delta = 0.8 * recent_delta + 0.2 * delta_R

                # log-space SMC update: log_weight += log(phi_t) - log(q(x_t))
                # phi_t = exp(beta * delta_R) -> log(phi_t) = beta * delta_R
                log_phi = beta * float(delta_R)
                log_q = math.log(max(topk_probs[sampled_idx_in_topk].item(), eps))
                p["log_weight"] += (log_phi - log_q)
                if (eos_id >= 0) and (sampled_token == eos_id):
                    p["finished"] = True
                continue  # next particle

            elif method == "tsmc_like":
                # simple twist: amplify delta_R by gamma before computing phi
                gamma = float(method_kwargs.get("gamma", 0.5))
                # sample from topk normally, then modify weight
                topk_probs = topk_vals / (topk_vals.sum() + eps)
                sampled_idx_in_topk = torch.multinomial(topk_probs, num_samples=1).item()
                sampled_token = int(topk_indices[sampled_idx_in_topk].item())
                p["ids"].append(sampled_token)
                delta_R = _compute_delta_R(reward_calc, tokenizer, p["ids"])
                recent_delta = 0.8 * recent_delta + 0.2 * delta_R
                # twist factor: exp(gamma * normalized_delta), we normalize delta by (1 + |delta|)
                norm_delta = float(delta_R) / (1.0 + abs(float(delta_R)))
                log_phi = beta * float(delta_R) * (1.0 + gamma * norm_delta)
                log_q = math.log(max((topk_probs[sampled_idx_in_topk].item()), eps))
                p["log_weight"] += (log_phi - log_q)
                if (eos_id >= 0) and (sampled_token == eos_id):
                    p["finished"] = True
                continue

            # default fallback sampling path (method not recognized or adaptive where we continue)
            topk_vals = topk_vals.detach()
            if topk_vals.sum() <= 0.0:
                topk_probs = torch.ones_like(topk_vals) / float(topk_vals.numel())
            else:
                topk_probs = topk_vals / topk_vals.sum()

            sampled_idx_in_topk = torch.multinomial(topk_probs, num_samples=1).item()
            sampled_token = int(topk_indices[sampled_idx_in_topk].item())
            p["ids"].append(sampled_token)

            # update delta_R and log_weight for default/adaptive_topk
            delta_R = _compute_delta_R(reward_calc, tokenizer, p["ids"])
            recent_delta = 0.8 * recent_delta + 0.2 * delta_R
            log_phi = beta * float(delta_R)
            log_q = math.log(max((topk_probs[sampled_idx_in_topk].item()), eps))
            p["log_weight"] += (log_phi - log_q)

            if (eos_id >= 0) and (sampled_token == eos_id):
                p["finished"] = True

        # Resampling: log-sum-exp trick
        if step < max_new_tokens:
            log_ws = torch.tensor([p["log_weight"] for p in particles], dtype=torch.double)
            max_lw = log_ws.max()
            stable = (log_ws - max_lw).exp()
            total = stable.sum()
            if total.item() <= 0.0 or not torch.isfinite(stable).all():
                # fallback: uniform resample
                indices = torch.randint(0, N, (N,))
            else:
                probs = stable / total
                indices = torch.multinomial(probs, num_samples=N, replacement=True)

            # perform resample: copy chosen particle states, reset log_weight to 0
            new_particles = []
            for idx in indices.tolist():
                chosen = particles[int(idx)]
                new_particles.append({
                    "ids": list(chosen["ids"]),
                    "log_weight": 0.0,
                    "finished": bool(chosen.get("finished", False))
                })
            particles = new_particles

    # finalize normalized weights
    log_ws = torch.tensor([p["log_weight"] for p in particles], dtype=torch.double)
    max_lw = log_ws.max()
    stable = (log_ws - max_lw).exp()
    total = stable.sum().item()
    if total <= 0.0:
        normalized = [1.0 / N] * N
    else:
        normalized = (stable / total).tolist()

    # prepare outputs: return stable weights (unnormalized) in case user wants them, and normalized
    prompt_len = prompt_len
    samples_out = []
    unnormalized = stable.tolist()
    for p, w in zip(particles, unnormalized):
        cont_ids = p["ids"][prompt_len:]
        txt = tokenizer.decode(cont_ids, skip_special_tokens=True).strip() if cont_ids else ""
        samples_out.append({"text": txt, "weight": float(w)})

    return {"samples": samples_out, "normalized_weights": normalized}

# utility: list available methods


def available_methods() -> List[str]:
    return ["adaptive_topk", "rarity_boost", "tsmc_like"]
