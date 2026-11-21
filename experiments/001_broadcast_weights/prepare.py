"""Fix every sample of part A before any measure runs: the J-lens token sample, the MLP neuron
sample, and (when the text can be read) the passages and positions. Writes samples_<model>.json.

  python prepare.py [--model gpt2] [--text]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--text", action="store_true", help="also fix the passages and positions")
    ap.add_argument("--variant", default=None, help="post-hoc token sample: english")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    model = args.model or cfg["model"]
    out_path = HERE / f"samples_{model}.json"
    out = json.load(open(out_path)) if out_path.exists() else {}

    import transformers
    from wsb.load import MODELS
    tok = transformers.AutoTokenizer.from_pretrained(MODELS[model]["name"])
    conf = transformers.AutoConfig.from_pretrained(MODELS[model]["name"]).get_text_config()
    seed, n = cfg["seed"], cfg["populations"]["n"]

    if "token_ids" not in out:
        special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        pool = [i for i in range(tok.vocab_size) if i not in special
                and any(ch.isalpha() for ch in tok.decode([i]))]
        out["token_pool_size"] = len(pool)
        out["token_ids"] = sorted(random.Random(seed).sample(pool, n))
    if "neuron_ids" not in out:
        n_neurons = getattr(conf, "intermediate_size", None) or getattr(conf, "n_inner", None) or 4 * conf.hidden_size
        out["n_neurons"] = n_neurons
        out["neuron_ids"] = sorted(random.Random(seed + 10).sample(range(n_neurons), n))

    if args.variant == "english":   # post-hoc: whole English words with a leading space, >= 3 letters
        import re
        special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        pool = [i for i in range(tok.vocab_size) if i not in special and re.fullmatch(r" [A-Za-z]{3,}", tok.decode([i]))]
        v = dict(token_pool_size=len(pool), token_ids=sorted(random.Random(seed + 40).sample(pool, n)))
        json.dump(v, open(HERE / f"samples_{model}_english.json", "w"))
        print("english pool", len(pool))
        return

    if args.text and "passages" not in out:
        from wsb.text import articles, passage_ids, wikitext_lines
        t = cfg["text"]
        arts = articles(wikitext_lines())
        keep = [(i, ids) for i, a in enumerate(arts) if (ids := passage_ids(tok, a, t["passage_tokens"])) is not None]
        rng = random.Random(seed + 20)
        chosen = sorted(rng.sample(keep, t["n_passages"]))
        out["n_articles"], out["n_articles_long_enough"] = len(arts), len(keep)
        out["passages"] = [dict(article=i, ids=ids,
                                positions=sorted(rng.sample(range(t["first_position"], t["passage_tokens"]),
                                                            t["positions_per_passage"])))
                           for i, ids in chosen]
    json.dump(out, open(out_path, "w"))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})


if __name__ == "__main__":
    main()
