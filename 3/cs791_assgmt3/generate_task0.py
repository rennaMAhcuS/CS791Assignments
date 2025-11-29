#!/usr/bin/env python3
"""
Task 0: Core Baseline Decoding Implementations

Implemented Algorithms:
    1. Greedy Decoding: Deterministic selection of maximum likelihood tokens
    2. Temperature Sampling: Stochastic sampling with temperature-scaled distribution
    3. Top-k Sampling: Restricted stochastic sampling from k most probable tokens
"""

from typing import Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model(model_name: str, hf_token: str, device: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM, int]:
    """Load and initialize HuggingFace model and tokenizer for baseline decoding.

    This function handles the complete model initialization pipeline including tokenizer
    configuration, model loading, device placement, and special token identification.
    Proper setup is critical for consistent baseline performance across all decoding methods.

    Args:
        model_name (str): HuggingFace model repository identifier
            Examples: "meta-llama/Llama-2-7b-hf", "gpt2", "microsoft/DialoGPT-medium"
        hf_token (str): HuggingFace authentication token for accessing gated models
            Required for models like LLaMA, GPT-4, or other restricted access models
        device (str): PyTorch device specification for model placement
            Examples: "cuda:0", "cuda:1", "cpu", "mps" (for Apple Silicon)

    Returns:
        Tuple[AutoTokenizer, AutoModelForCausalLM, int]: Model components for generation:
            - tokenizer (AutoTokenizer): Configured tokenizer with proper padding setup
            - model (AutoModelForCausalLM): Model in evaluation mode, placed on specified device
            - eos_id (int): End-of-sequence token ID for generation termination
    """
    # Load tokenizer
    use_auth = hf_token if hf_token else None
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=use_auth, trust_remote_code=True)
    # Ensure tokenizer has eos token
    if tokenizer.eos_token is None:
        # fallback: try common tokens
        if tokenizer.sep_token is not None:
            tokenizer.eos_token = tokenizer.sep_token
        elif "" in tokenizer.get_vocab():
            tokenizer.eos_token = ""
        else:
            # set eos to last vocab id (best-effort)
            tokenizer.eos_token = tokenizer.convert_ids_to_tokens(len(tokenizer) - 1)

    # Load model
    model = AutoModelForCausalLM.from_pretrained(model_name, token=use_auth, trust_remote_code=True)
    model.eval()
    # Move model to device
    try:
        model.to(device)
    except Exception:
        # fallback to cpu
        model.to("cpu")

    # Determine eos id
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        # try sep token id or set -1
        eos_id = tokenizer.sep_token_id or -1

    return tokenizer, model, eos_id


@torch.no_grad()
def greedy_decode(tokenizer, model, prefix: str, max_new: int, eos_id: int) -> str:
    """Perform greedy decoding for deterministic text generation.

    Args:
        tokenizer (AutoTokenizer): HuggingFace tokenizer for encoding/decoding
        model (AutoModelForCausalLM): Causal language model in evaluation mode
        prefix (str): Input text prompt to continue
        max_new (int): Maximum number of new tokens to generate
        eos_id (int): End-of-sequence token ID for early termination

    Returns:
        str: Generated text continuation (excluding input prefix)
    """
    device = next(model.parameters()).device
    inputs = tokenizer(prefix, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        eos_token_id=eos_id,
        pad_token_id=tokenizer.eos_token_id  # avoid warning when no pad token
    )
    # out includes input tokens; extract newly generated tokens
    generated_ids = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def temperature_decode(tokenizer, model, prefix: str, max_new: int, eos_id: int, tau: float) -> str:
    """Perform temperature sampling for controllable stochastic text generation.

    Args:
        tokenizer (AutoTokenizer): HuggingFace tokenizer for encoding/decoding
        model (AutoModelForCausalLM): Causal language model in evaluation mode
        prefix (str): Input text prompt to continue
        max_new (int): Maximum number of new tokens to generate
        eos_id (int): End-of-sequence token ID for early termination
        tau (float): Temperature parameter controlling randomness (must be > 0)

    Returns:
        str: Generated text continuation (excluding input prefix)
    """
    if tau <= 0.0:
        raise ValueError("Temperature tau must be > 0")

    device = next(model.parameters()).device
    inputs = tokenizer(prefix, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=True,
        temperature=float(tau),
        eos_token_id=eos_id,
        pad_token_id=tokenizer.eos_token_id,
        top_k=0,      # don't apply top-k unless user asked
        top_p=1.0
    )
    generated_ids = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def topk_decode(tokenizer, model, prefix: str, max_new: int, eos_id: int, k: int) -> str:
    """Perform top-k sampling for controlled diversity in text generation.

    Args:
        tokenizer (AutoTokenizer): HuggingFace tokenizer for encoding/decoding
        model (AutoModelForCausalLM): Causal language model in evaluation mode
        prefix (str): Input text prompt to continue
        max_new (int): Maximum number of new tokens to generate
        eos_id (int): End-of-sequence token ID for early termination
        k (int): Number of top tokens to consider (must be >= 1)

    Returns:
        str: Generated text continuation (excluding input prefix)
    """
    if k < 1:
        raise ValueError("k must be >= 1 for top-k sampling")

    device = next(model.parameters()).device
    inputs = tokenizer(prefix, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=True,
        top_k=int(k),
        eos_token_id=eos_id,
        pad_token_id=tokenizer.eos_token_id
    )
    generated_ids = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
