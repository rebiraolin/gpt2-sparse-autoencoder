"""Put the rebuilt signals back into GPT-2. How much of its skill is kept?

    python useful.py
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from compare import pca_directions, pca_rebuild
from sae import PENALTIES, load, load_sae

PASSAGES = 150


@torch.no_grad()
def main():
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
    x, _, mean, scale = load("train")
    directions = pca_directions(x)
    passages = [p for p in torch.load("data/test.pt", weights_only=True)["passages"] if len(p) > 8][:PASSAGES]
    change = {"now": None}

    def swap(_module, _inputs, output):
        if change["now"] is None:
            return output
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        # The first token is left as it is, as in training.
        hidden[0, 1:] = change["now"]((hidden[0, 1:] - mean) / scale) * scale + mean
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    model.transformer.h[6].register_forward_hook(swap)

    def loss(how) -> float:
        change["now"] = how
        total = count = 0
        for ids in passages:
            scores = model(ids[None]).logits[0]
            # From the second token on: predictions made from changed signals.
            total += F.cross_entropy(scores[1:-1], ids[2:], reduction="sum").item()
            count += len(ids) - 2
        return total / count

    untouched, average = loss(None), loss(torch.zeros_like)
    kept = lambda value: (average - value) / (average - untouched)
    report = {"untouched_loss": untouched, "average_signal_loss": average, "rows": []}
    active = {r["penalty"]: r["active"] for r in json.loads(Path("results/compare.json").read_text())}
    for penalty in PENALTIES:
        sae, k = load_sae("real", penalty, 1), active[penalty]
        report["rows"].append({
            "penalty": penalty,
            "active": k,
            "sae": kept(loss(lambda h: sae(h)[0])),
            "pca_best_per_token": kept(loss(lambda h: pca_rebuild(h, directions, k, True))),
        })
        print(report["rows"][-1], flush=True)
    Path("results/useful.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
