"""Train the networks.

    python train.py real 1        one random start on GPT-2's signals
    python train.py fake 1        the same on fake data with equal averages and correlations
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from sae import PENALTIES, SAE, load, score

STEPS = 4000
BATCH = 1024


def fake_like(x, others, seed: int = 0):
    """Random data with the correlations of the real signals and nothing else."""
    root = torch.linalg.cholesky(torch.cov(x.T) + 1e-4 * torch.eye(x.shape[1]))
    source = torch.Generator().manual_seed(seed)
    return [torch.randn(len(q), x.shape[1], generator=source) @ root.T for q in (x, *others)]


def train(x, penalty: float, seed: int, steps: int = STEPS) -> SAE:
    torch.manual_seed(seed)
    sae = SAE()
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3)
    # Constant, then falling to zero over the last fifth.
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (steps - step) / (steps / 5))
    )
    for _ in range(steps):
        batch = x[torch.randint(0, len(x), (BATCH,))]
        rebuilt, features = sae(batch)
        loss = F.mse_loss(rebuilt, batch) + penalty * features.sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():  # directions keep length 1, or the penalty could be cheated
            sae.decoder.copy_(F.normalize(sae.decoder, dim=1))
    return sae.eval()


if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2])
    Path("models").mkdir(exist_ok=True)
    x, validation, test = (load(split)[0] for split in ("train", "validation", "test"))
    if kind == "fake":
        x, validation, test = fake_like(x, (validation, test))
    rows = []
    for penalty in PENALTIES:
        sae = train(x, penalty, seed)
        torch.save(sae.state_dict(), f"models/{kind}_{penalty:g}_{seed}.pt")
        row = {"kind": kind, "penalty": penalty, "seed": seed}
        for name, part in (("train", x[:40_000]), ("validation", validation), ("test", test)):
            row[name] = score(sae, part)
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(f"results/train_{kind}_{seed}.json").write_text(json.dumps(rows, indent=2))
