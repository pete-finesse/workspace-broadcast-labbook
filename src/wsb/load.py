"""Load a model, its tokenizer and its J-lens from the local Hugging Face cache (no downloads)."""
from __future__ import annotations

import os

import torch

from .arch import Arch

MODELS = {
    "gpt2": dict(name="openai-community/gpt2", lens_repo="neuronpedia/jacobian-lens",
                 lens_file="gpt2-small/jlens/Salesforce-wikitext/gpt2_jacobian_lens.pt", lens_revision=None),
    "qwen3.5-4b": dict(name="Qwen/Qwen3.5-4B", lens_repo="neuronpedia/jacobian-lens",
                       lens_file="qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
                       lens_revision="qwen-n1000"),
    "qwen3-14b": dict(name="Qwen/Qwen3-14B", lens_repo="neuronpedia/jacobian-lens",
                      lens_file="qwen3-14b/jlens/Salesforce-wikitext/Qwen3-14B_jacobian_lens.pt",
                      lens_revision=None),
    "qwen3.6-27b": dict(name="Qwen/Qwen3.6-27B", lens_repo="neuronpedia/jacobian-lens",
                        lens_file="qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
                        lens_revision="qwen-n1000"),
}


def load(model: str, dtype: str = "float32", device: str = "cuda") -> Arch:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import jlens
    import transformers
    from huggingface_hub import hf_hub_download

    m = MODELS[model]
    hf = transformers.AutoModelForCausalLM.from_pretrained(m["name"], dtype=getattr(torch, dtype)).to(device)
    hf.eval()
    for p in hf.parameters():
        p.requires_grad_(False)
    tok = transformers.AutoTokenizer.from_pretrained(m["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    path = hf_hub_download(m["lens_repo"], m["lens_file"], revision=m["lens_revision"])
    lens = jlens.JacobianLens.load(path)
    return Arch(hf, tok, lens)
