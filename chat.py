from __future__ import annotations

import argparse

import torch

from llm52 import MiniGPT, ModelConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tokens with trained MiniGPT")
    parser.add_argument("--prompt-token", type=int, default=42)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--checkpoint", type=str, default="llm52.pt")
    args = parser.parse_args()

    cfg = ModelConfig()
    model = MiniGPT(cfg)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    idx = torch.tensor([[args.prompt_token]], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=args.tokens)
    print(out[0].tolist())


if __name__ == "__main__":
    main()
