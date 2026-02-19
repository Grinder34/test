from __future__ import annotations

import argparse

import torch
from torch.optim import AdamW

from llm52 import MiniGPT, ModelConfig


def random_batch(batch_size: int, seq_len: int, vocab_size: int, device: str):
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train minimal GPT scaffold")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig(max_seq_len=args.seq_len)
    model = MiniGPT(cfg).to(device)
    opt = AdamW(model.parameters(), lr=args.lr)

    model.train()
    for step in range(1, args.steps + 1):
        x, y = random_batch(args.batch_size, args.seq_len, cfg.vocab_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 20 == 0 or step == 1:
            print(f"step={step} loss={loss.item():.4f}")

    torch.save(model.state_dict(), "llm52.pt")
    print("saved -> llm52.pt")


if __name__ == "__main__":
    main()
