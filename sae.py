"""The sparse autoencoder, and helpers shared by the other scripts."""
import torch
import torch.nn.functional as F

FEATURES = 1024
PENALTIES = (1e-3, 2e-3, 4e-3, 8e-3)
SEEDS = (1, 2, 3)
ON = 1e-6  # a feature counts as switched on above this


class SAE(torch.nn.Module):
    def __init__(self, width: int = 768, features: int = FEATURES):
        super().__init__()
        directions = F.normalize(torch.randn(features, width), dim=1)
        self.decoder = torch.nn.Parameter(directions)
        self.encoder = torch.nn.Parameter(directions.clone())
        self.bias = torch.nn.Parameter(torch.zeros(features))

    def encode(self, x):
        return F.relu(x @ self.encoder.T + self.bias)

    def forward(self, x):
        features = self.encode(x)
        return features @ self.decoder, features


def load(split: str):
    """Signals with the training average removed and a typical size of 1."""
    train = torch.load("data/train.pt", weights_only=True)["signals"].float()
    mean = train.mean(0)
    scale = (train - mean).square().mean().sqrt()
    data = torch.load(f"data/{split}.pt", weights_only=True)
    return (data["signals"].float() - mean) / scale, data, mean, scale


def load_sae(kind: str, penalty: float, seed: int) -> SAE:
    sae = SAE()
    sae.load_state_dict(torch.load(f"models/{kind}_{penalty:g}_{seed}.pt", weights_only=True))
    return sae.eval()


def explained(x, rebuilt) -> float:
    error = (x - rebuilt).square().sum(1).mean()
    return (1 - error / (x - x.mean(0)).square().sum(1).mean()).item()


@torch.no_grad()
def score(sae: SAE, x) -> dict:
    rebuilt, features = sae(x)
    on = features > ON
    return {
        "explained": explained(x, rebuilt),
        "active": on.float().sum(1).mean().item(),
        "never_on": int((~on.any(0)).sum()),
    }
