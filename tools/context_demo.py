#!/usr/bin/env python3
"""One token of context is not enough.

The bigram model looks at exactly one token and predicts the next. That is
its whole world, and it means the prediction after a given token is always
the same prediction, no matter what came before it.

This file shows that directly. Take the word "was" in two different stories.
The bigram gives both the identical answer, because both are just "was".
Anything that reads what came before would not.

That gap is what section 4 exists to close.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.nn import functional as F

from quill.data import TOKENIZER_PATH, TOKENS_PATH, load_tokens
from quill.model import Bigram, Config
from quill.tokenizer import Tokenizer


def train_bigram(data, vocab_size, steps=300, seed=1337):
    """Train the bigram model just enough to have opinions.

    data        the tokens to learn from
    vocab_size  how many tokens exist
    steps       how many optimizer steps
    seed        fixes the run

    Returns the trained model. This is a few hundred steps, not a real
    training run. We only need it confident enough that its predictions
    mean something.
    """
    torch.manual_seed(seed)
    model = Bigram(Config(vocab_size=vocab_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(seed)

    for _ in range(steps):
        starts = torch.randint(len(data) - 65, (64,), generator=generator)
        x = torch.stack([data[i:i + 64] for i in starts])
        y = torch.stack([data[i + 1:i + 65] for i in starts])

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return model


def top_guesses(model, tokenizer, token_id, k=5):
    """What does the model think comes after this token?

    model       a trained Bigram
    tokenizer   the tokenizer that produced token_id
    token_id    the token to ask about
    k           how many guesses to return
    """
    with torch.no_grad():
        logits, _ = model(torch.tensor([[token_id]]))

    probs = F.softmax(logits[0, 0], dim=-1)
    best = torch.topk(probs, k)

    return [(tokenizer.decode([i.item()]), p.item())
            for i, p in zip(best.indices, best.values)]


def main():
    if not TOKENS_PATH.exists():
        print("run main.py tokenizer and main.py tokens first")
        return 1

    tokenizer = Tokenizer.load(TOKENIZER_PATH)
    data = load_tokens()[:2_000_000]

    model = train_bigram(data, tokenizer.vocab_size)

    contexts = [
        "The little girl was",
        "The enormous grey elephant was",
        "Yesterday the broken window was",
    ]

    print("three different sentences, all ending in the same token:")
    print()

    for text in contexts:
        ids = tokenizer.encode(text)
        last = ids[-1]
        guesses = top_guesses(model, tokenizer, last)
        shown = "  ".join(f"{word!r} {p:.1%}" for word, p in guesses)
        print(f"  {text!r}")
        print(f"    last token {last} is {tokenizer.decode([last])!r}")
        print(f"    guesses: {shown}")
        print()

    print("The three guesses are identical, because the three last tokens")
    print("are identical. Everything before the last token was thrown away.")
    print()
    print("A model that could read the whole sentence would not guess the")
    print("same thing after 'elephant was' as after 'window was'.")


if __name__ == "__main__":
    sys.exit(main())
