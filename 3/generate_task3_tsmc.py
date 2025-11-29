"""Twisted Sequential Monte Carlo (TSMC) implementation - simplified for assignment."""

from __future__ import annotations

import math
import os
import random
from typing import Dict, List, Tuple, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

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
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, use_auth_token=hf_token)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, use_auth_token=hf_token).to(device)
    model.eval()
    return tokenizer, model, tokenizer.eos_token_id


def cal_intermediate_target_dist(reward_calc: FastRewardCalculator, tokenizer, beta: float,
                                 full_ids: List[int]) -> float:
    """
    Args:
        reward_calc: FastRewardCalculator (token_lm.logp available).
        tokenizer: for ids→tokens conversion.
        full_ids: current full context ids (prompt + generated so far).

    Returns:
        float ΔR_t ≥ 0.
    """
    log_p = 0.0
    if hasattr(reward_calc, "get_seq_logprob"):
        log_p = reward_calc.get_seq_logprob(full_ids)
    elif hasattr(reward_calc, "token_lm") and hasattr(reward_calc.token_lm, "logp"):
        log_p = reward_calc.token_lm.logp(full_ids)

    R = 0.0
    for name in ("seq_reward", "get_reward_from_ids", "R"):
        if hasattr(reward_calc, name):
            try:
                R = getattr(reward_calc, name)(full_ids)
                break
            except Exception:
                continue
    return float(log_p + beta * R)


def cal_twist_function(reward_calc: FastRewardCalculator, tokenizer, beta: float, seq_ids: List[int]) -> float:
    """
    Inputs:
        reward_calc: FastRewardCalculator with token_lm access.
        tokenizer: to convert ids→tokens.
        seq_ids: current full context ids (prompt + generated).

    Returns:
        Expected positive delta (float) ≥ 0.
        
    Note:
        you are allowed to define additional helper functions if needed in FastRewardCalculator class for calculation of expectation.
    """
    L = len(seq_ids)
    if L >= 2 and hasattr(reward_calc, "expected_next_trigram_reward"):
        bigram = (seq_ids[-2], seq_ids[-1])
        exp_r = reward_calc.expected_next_trigram_reward(bigram)
        return math.exp(beta * exp_r)
    elif L >= 1 and hasattr(reward_calc, "expected_next_bigram_reward"):
        unigram = seq_ids[-1]
        exp_r = reward_calc.expected_next_bigram_reward(unigram)
        return math.exp(beta * exp_r)
    return 1.0


@torch.no_grad()
def tsmc_for_prompt(tokenizer: Any, model: Any, reward_calc: Any, *, prefix: str, N: int, max_new_tokens: int,
                    eos_id: int, beta: float, k: int, ) -> Dict:
    """Run TSMC for a single prompt.

    Inputs:
      tokenizer, model: HF components from load_model.
      reward_calc: FastRewardCalculator.
      prefix: full prompt string fed to the model (instruction + space + prefix).
      N: number of particles.
      max_new_tokens: continuation budget.
      eos_id: stopping id.
      beta: reward scale.
      k: top-k for base proposal.

    Output dict (minimal for eval):
      {
        "samples": [ {"text": str, "weight": float}, ... ],   # length N
        "normalized_weights": [float, ...]                    # softmax over final log_w
      }
    """
    device = next(model.parameters()).device
    prefix_ids = tokenizer(prefix, return_tensors="pt")["input_ids"][0].tolist()
    particles = [list(prefix_ids) for _ in range(N)]
    log_w = [0.0] * N

    for t in range(1, max_new_tokens + 1):
        next_tokens, token_logps = [], []
        for seq in particles:
            logits = model(torch.tensor([seq], device=device)).logits[0, -1]
            probs = torch.softmax(logits, dim=-1)
            topk = torch.topk(probs, k)
            ids, vals = topk.indices.tolist(), topk.values.tolist()
            vals = [v / sum(vals) for v in vals]
            chosen = random.choices(ids, weights=vals, k=1)[0]
            logp = torch.log_softmax(logits, dim=-1)[chosen].item()
            next_tokens.append(chosen)
            token_logps.append(logp)

        new_particles, new_log_w = [], []
        for i, seq in enumerate(particles):
            new_seq = seq + [next_tokens[i]]
            phi_t = cal_twist_function(reward_calc, tokenizer, beta, new_seq)
            phi_prev = cal_twist_function(reward_calc, tokenizer, beta, seq)
            lw = log_w[i] + math.log(max(phi_t, 1e-30)) - math.log(max(phi_prev, 1e-30)) - token_logps[i]
            new_particles.append(new_seq)
            new_log_w.append(lw)

        particles, log_w = new_particles, new_log_w

        if t < max_new_tokens:
            max_lw = max(log_w)
            w = [math.exp(lw - max_lw) for lw in log_w]
            probs = [wi / sum(w) for wi in w]
            idxs = random.choices(range(N), weights=probs, k=N)
            particles = [particles[j] for j in idxs]
            log_w = [log_w[j] for j in idxs]

    max_lw = max(log_w)
    w = [math.exp(lw - max_lw) for lw in log_w]
    norm_w = [wi / sum(w) for wi in w]

    samples = [{"text": tokenizer.decode(p[len(prefix_ids):], skip_special_tokens=True), "weight": math.exp(lw)} for
               p, lw in zip(particles, log_w)]
    return {"samples": samples, "normalized_weights": norm_w}
