"""Save GPT-2's block 6 signals for WikiText-2 tokens, without first tokens.

    python collect.py
"""
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

LAYER = 7  # hidden_states[0] is the embedding, so 7 is the output of block 6
LENGTH = 128
TOKENS = {"train": 200_000, "validation": 20_000, "test": 40_000}
OUT = Path("data")


def passages(split: str) -> list[str]:
    path = hf_hub_download(
        "Salesforce/wikitext",
        f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    text = pd.read_parquet(path)["text"].str.strip()
    text = text[(text != "") & ~text.str.startswith("=")]
    # Shuffled, so the tokens come from many articles and not only the first few.
    return text.sample(frac=1, random_state=0).tolist()


@torch.inference_mode()
def collect(split: str, tokenizer, model) -> None:
    signals, ids, where, count = [], [], [], 0
    for number, text in enumerate(passages(split)):
        tokens = tokenizer(text, truncation=True, max_length=LENGTH, return_tensors="pt")
        length = tokens["input_ids"].shape[1]
        if length < 2:
            continue
        hidden = model(**tokens, output_hidden_states=True).hidden_states[LAYER][0]
        take = min(length, TOKENS[split] - count + 1)
        signals.append(hidden[1:take].half())
        ids.append(tokens["input_ids"][0, :take])
        where += [(number, position) for position in range(1, take)]
        count += take - 1
        if count >= TOKENS[split]:
            break
    torch.save(
        {"signals": torch.cat(signals), "passages": ids, "where": torch.tensor(where)},
        OUT / f"{split}.pt",
    )
    print(split, count, "tokens from", len(ids), "passages", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    model = AutoModel.from_pretrained("openai-community/gpt2").eval()
    for split in TOKENS:
        collect(split, tokenizer, model)
