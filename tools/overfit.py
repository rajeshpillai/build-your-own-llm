#!/usr/bin/env python3
"""Overfitting, reproduced on purpose.

The whole reason for holding data back is easier to believe once you have
watched it happen. So this file makes it happen deliberately.

Train the model on a very small piece of text. The training loss falls, and
keeps falling, and looks wonderful. The validation loss falls for a while and
then turns around and climbs.

The moment they part company is the moment the model stops learning the
language and starts learning the specific text. Nothing warns you. The
training loss, which is the number you are watching, looks better than ever.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from quill.data import TOKENS_PATH, load_tokens
from quill.model import Config, Quill
from quill.train import estimate_loss
from tools.plot_loss import plot, table

TINY = 20_000        # tokens to train on. Small enough to memorise.
STEPS = 3000
SEED = 1337


def main():
    if not TOKENS_PATH.exists():
        print("run main.py tokenizer and main.py tokens first")
        return 1

    tokens = load_tokens()

    # A deliberately tiny training set, and a validation set from somewhere
    # else in the file entirely.
    train_data = tokens[:TINY]
    val_data = tokens[10_000_000:10_000_000 + TINY]

    config = Config(vocab_size=1024, block_size=64, n_embd=128, n_head=4,
                    n_layer=3)

    torch.manual_seed(SEED)
    model = Quill(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(SEED)

    print(f"training on {TINY:,} tokens, which is far too few")
    print(f"parameters  {model.n_parameters():,}")
    print()

    history = []

    for step in range(STEPS + 1):
        if step % 250 == 0:
            losses = estimate_loss(
                model, {"train": train_data, "val": val_data},
                config.block_size, 32, n_batches=20,
                generator=torch.Generator().manual_seed(SEED),
            )
            history.append((step, losses["train"], losses["val"]))

        starts = torch.randint(len(train_data) - config.block_size - 1,
                               (32,), generator=generator)
        x = torch.stack([train_data[i:i + config.block_size] for i in starts])
        y = torch.stack([train_data[i + 1:i + config.block_size + 1]
                         for i in starts])

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(table(history))
    print()
    print(plot(history))
    print()

    best_step, _, best_val = min(history, key=lambda h: h[2])
    final_step, final_train, final_val = history[-1]

    print(f"validation was best at step {best_step}, at {best_val:.4f}")
    print(f"by step {final_step} training was {final_train:.4f} "
          f"and validation was {final_val:.4f}")
    print()
    print("Training kept improving. The model did not.")


if __name__ == "__main__":
    sys.exit(main())
