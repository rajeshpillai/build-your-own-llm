#!/usr/bin/env python3
"""One number that scores a guess.

Training needs a single number to make smaller. Cross entropy is that number.

It is simpler than the name suggests. Look up the probability the model gave
to the token that actually came next. Take its natural logarithm. Flip the
sign. Average that over every prediction.

A probability of 1 scores 0, because the log of 1 is 0. A probability of 0.5
scores 0.69. A probability near zero scores a very large number. So the loss
is small when the model was confident and right, and large when it was
confident and wrong.

The useful thing to work out before you train anything: a model that has
learned nothing spreads its probability evenly over the vocabulary, so it
gives the right answer a probability of one over the vocabulary size, and
scores the natural log of the vocabulary size. If your loss does not beat
that number, nothing has been learned yet.
"""

import math
import sys

import torch
from torch.nn import functional as F


def loss_for_probability(p):
    """The loss for one prediction that gave the right answer probability p.

    p  the probability the model put on the correct token
    """
    return -math.log(p)


def main():
    print("what one prediction costs:")
    for p in (0.99, 0.75, 0.5, 0.25, 0.1, 0.01):
        print(f"  probability {p:5.2f}  ->  loss {loss_for_probability(p):.4f}")
    print()

    for vocab_size in (68, 1024, 50257):
        expected = math.log(vocab_size)
        print(f"vocabulary {vocab_size:6,}  an untrained model scores "
              f"{expected:.4f}")
    print()

    # Check that against what an untrained model really does.
    torch.manual_seed(1337)
    vocab_size = 1024
    B, T = 4, 16

    logits = torch.randn(B, T, vocab_size) * 0.02
    targets = torch.randint(vocab_size, (B, T))

    loss = F.cross_entropy(logits.view(B * T, vocab_size), targets.view(B * T))

    print(f"an untrained model on random targets: {loss.item():.4f}")
    print(f"the natural log of {vocab_size}:        "
          f"{math.log(vocab_size):.4f}")
    print()
    print("They match, and that is the number to beat.")


if __name__ == "__main__":
    sys.exit(main())
