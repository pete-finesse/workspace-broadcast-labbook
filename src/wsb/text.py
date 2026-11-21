"""WikiText-103 validation passages from the local Hugging Face cache."""
from __future__ import annotations

import glob
import os
import re

ARTICLE = re.compile(r"^ = [^=].* = $")


def wikitext_lines() -> list[str]:
    import pyarrow.parquet as pq

    root = os.path.join(os.environ.get("HF_HOME", ""), "hub", "datasets--Salesforce--wikitext", "snapshots")
    files = sorted(glob.glob(os.path.join(root, "*", "wikitext-103-raw-v1", "validation-*.parquet")))
    if not files:
        raise FileNotFoundError("WikiText-103 validation parquet not in the cache")
    return [t for f in files for t in pq.read_table(f, columns=["text"]).column("text").to_pylist()]


def articles(lines: list[str]) -> list[str]:
    """Split the validation split into articles at ' = Title = ' lines (single '=')."""
    out, cur = [], []
    for ln in lines:
        if ARTICLE.match(ln.rstrip("\n")):
            if cur:
                out.append("".join(cur))
            cur = []
        cur.append(ln)
    if cur:
        out.append("".join(cur))
    return [a.strip() for a in out]


def chunks(tok, text: str, n_tokens: int) -> list[list[int]]:
    """Consecutive non-overlapping n_tokens-token chunks of an article, from its start (BOS first if any)."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ids = tok(text, add_special_tokens=False)["input_ids"]
    m = n_tokens - len(bos)
    return [bos + ids[i:i + m] for i in range(0, len(ids) - m + 1, m)]


def passage_ids(tok, text: str, n_tokens: int) -> list[int] | None:
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ids = bos + tok(text, add_special_tokens=False)["input_ids"]
    return ids[:n_tokens] if len(ids) >= n_tokens else None
