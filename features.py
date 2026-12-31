"""Are the features readable, and do they come back with another random start?

    python features.py
"""
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from compare import pca_directions
from sae import FEATURES, ON, PENALTIES, SEEDS, load, load_sae

TOP = 12
SAME = 8
PER_PASSAGE = 2


def strongest(values, passage):
    """The 12 tokens where a feature is strongest, at most two from one passage."""
    picked, seen = [], Counter()
    for i in values.topk(200).indices.tolist():
        if values[i] <= ON:
            break
        if seen[passage[i]] < PER_PASSAGE:
            seen[passage[i]] += 1
            picked.append(i)
            if len(picked) == TOP:
                return picked
    return None  # on too rarely to judge


def readable(features, words, passage):
    """For each feature: how many of its 12 strongest tokens are the same word."""
    counts = []
    for f in range(features.shape[1]):
        top = strongest(features[:, f], passage)
        counts.append(Counter(words[i] for i in top).most_common(1)[0][1] if top else None)
    return counts


def share(counts) -> float:
    """Features that are on too rarely to judge count as not readable."""
    return sum(c is not None and c >= SAME for c in counts) / len(counts)


def matches(a, b):
    return (F.normalize(a, dim=1) @ F.normalize(b, dim=1).T).max(1).values


@torch.no_grad()
def main():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    x, data, _, _ = load("test")
    # Row number -> passage and token. Passages were stored in the order they were read.
    order = {n: i for i, n in enumerate(dict.fromkeys(data["where"][:, 0].tolist()))}
    spots = [(order[n], p) for n, p in data["where"].tolist()]
    passage = [n for n, _ in spots]
    tokens = [tokenizer.decode(data["passages"][n][p : p + 1]) for n, p in spots]
    words = [t.strip().lower() for t in tokens]

    def context(i):
        n, p = spots[i]
        ids = data["passages"][n]
        return [tokenizer.decode(ids[max(0, p - 10) : p]), tokens[i], tokenizer.decode(ids[p + 1 : p + 6])]

    report = {"sae": [], "others": {}}
    for penalty in PENALTIES:
        saes = [load_sae("real", penalty, seed) for seed in SEEDS]
        for n, sae in enumerate(saes):
            features = sae.encode(x)
            counts = readable(features, words, passage)
            back = torch.stack([matches(sae.decoder, o.decoder) for m, o in enumerate(saes) if m != n]).min(0).values
            report["sae"].append({
                "penalty": penalty,
                "seed": SEEDS[n],
                "readable": share(counts),
                "stable": (back > 0.7).float().mean().item(),
                "too_rare_to_judge": sum(c is None for c in counts),
            })
            print(report["sae"][-1], flush=True)
            if n == 0:
                Path(f"results/features_{penalty:g}.json").write_text(json.dumps([
                    {
                        "feature": f,
                        "same_word": counts[f],
                        "stable": round(back[f].item(), 3),
                        "how_often_on": round((features[:, f] > ON).float().mean().item(), 4),
                        "top": [context(i) for i in strongest(features[:, f], passage) or []],
                    }
                    for f in range(FEATURES)
                ], ensure_ascii=False), encoding="utf-8")

    pca = x @ pca_directions(load("train")[0])[: FEATURES // 2].T
    torch.manual_seed(0)
    random = x @ F.normalize(torch.randn(FEATURES, x.shape[1]), dim=1).T
    for name, values in {
        "PCA": torch.cat([pca, -pca], 1),  # each direction has two ends
        "single neurons": torch.cat([x, -x], 1),
        "random directions": random,
    }.items():
        report["others"][name] = share(readable(values, words, passage))
        print(name, round(report["others"][name], 3), flush=True)
    Path("results/features.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
