"""Why the first result (97% explained) was misleading.

    python check_original.py
"""
import json

import torch
import torch.nn.functional as F

data = torch.load("original/test_activations.pt", map_location="cpu", weights_only=True)
x = data["activations"].float()
first = torch.tensor([m["token_position"] for m in data["metadata"]]) == 0


def explained(x, rebuilt):
    error = (x - rebuilt).square().sum(1).mean()
    return (1 - error / (x - x.mean(0)).square().sum(1).mean()).item()


size = x.norm(dim=1)
spread = (x - x.mean(0)).square().sum(1)
report = {
    "tokens": len(x),
    "first_tokens": int(first.sum()),
    "average_size_first": size[first].mean().item(),
    "average_size_others": size[~first].mean().item(),
    "variation_from_first_tokens": (spread[first].sum() / spread.sum()).item(),
}
for name, file in {"low": "sae_low_lambda_1e-06.pt", "high": "sae_high_lambda_0.01.pt"}.items():
    s = torch.load(f"original/checkpoints/{file}", map_location="cpu", weights_only=True)["model_state"]
    features = F.relu((x - s["center"]) @ s["encoder.weight"].T + s["encoder.bias"])
    rebuilt = features @ s["decoder.weight"].T + s["center"]
    on_first, on_others = features[first].mean(0), features[~first].mean(0)
    report[name] = {
        "explained_all_tokens": explained(x, rebuilt),
        "explained_without_first": explained(x[~first], rebuilt[~first]),
        "active": (features > 1e-6).float().sum(1).mean().item(),
        "features_spent_on_first_tokens": int((on_first > 10 * on_others.clamp_min(0.5)).sum()),
    }

with open("results/original_check.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
