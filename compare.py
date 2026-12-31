"""How well does each method rebuild GPT-2's signals, for the same number of active parts?

    python compare.py
"""
import json
from pathlib import Path

import torch

from sae import PENALTIES, SEEDS, explained, load


def pca_directions(x):
    return torch.linalg.eigh(torch.cov(x.T))[1].flip(1).T


def pca_rebuild(x, directions, k: int, per_token: bool):
    """Keep k directions: the same ones for every token, or the best k for each token."""
    amounts = x @ directions.T
    if per_token:
        best = amounts.abs().topk(k, dim=1).indices
        amounts = torch.zeros_like(amounts).scatter(1, best, amounts.gather(1, best))
    else:
        amounts[:, k:] = 0
    return amounts @ directions


if __name__ == "__main__":
    runs = {
        kind: [r for path in sorted(Path("results").glob(f"train_{kind}_*.json")) for r in json.loads(path.read_text())]
        for kind in ("real", "fake")
    }
    train, test = load("train")[0], load("test")[0]
    directions = pca_directions(train)
    rows = []
    for penalty in PENALTIES:
        mine = [r["test"] for r in runs["real"] if r["penalty"] == penalty]
        assert len(mine) == len(SEEDS)
        k = round(sum(r["active"] for r in mine) / len(mine))
        fake = [r["test"] for r in runs["fake"] if r["penalty"] == penalty]
        rows.append({
            "penalty": penalty,
            "active": k,
            "sae": [r["explained"] for r in mine],
            "pca_same_directions": explained(test, pca_rebuild(test, directions, k, False)),
            "pca_best_per_token": explained(test, pca_rebuild(test, directions, k, True)),
            "fake_data_sae": {"explained": fake[0]["explained"], "active": fake[0]["active"]},
        })
        print(json.dumps(rows[-1]), flush=True)
    Path("results/compare.json").write_text(json.dumps(rows, indent=2))
