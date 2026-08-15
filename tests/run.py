#!/usr/bin/env python3
"""Every check in the course, in one file.

Run it with:

    python tests/run.py

There is no test framework here. A framework would be one more thing to
install, and this course promised you one dependency.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from quill.data import get_batch, split
from quill.model import Bigram, Config, Quill, cross_entropy
from quill.sample import generate, top_k_filter
from quill.tokenizer import Tokenizer, count_pairs, merge, split_chunks

PASSED = 0
FAILED = []


def check(name, condition, detail=""):
    global PASSED
    if condition:
        PASSED += 1
        print(f"  ok    {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL  {name}   {detail}")


def section(title):
    print(f"\n{title}")


# ---------------------------------------------------------------- tokenizer

def test_tokenizer():
    section("tokenizer")

    counts = count_pairs([[1, 2, 1, 2, 3]])
    check("count_pairs finds a repeated pair", counts[(1, 2)] == 2)
    check("count_pairs finds a single pair", counts[(2, 3)] == 1)
    check("count_pairs ignores pairs across chunks",
          (3, 1) not in count_pairs([[1, 2, 3], [1, 2]]))

    check("merge replaces the pair",
          merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99])
    check("merge leaves a lone symbol alone",
          merge([1, 3, 2], (1, 2), 99) == [1, 3, 2])
    check("merge handles an overlapping run",
          merge([1, 1, 1], (1, 1), 99) == [99, 1])

    text = "the cat sat on the mat. the cat sat again."
    check("split_chunks rejoins exactly", "".join(split_chunks(text)) == text)
    check("split_chunks keeps the leading space",
          " cat" in split_chunks(text))

    tokenizer = Tokenizer()
    check("a fresh tokenizer has one token per byte",
          tokenizer.vocab_size == 256)

    tokenizer.train(text * 20, vocab_size=270)
    check("training adds the merges asked for",
          tokenizer.vocab_size == 270, f"got {tokenizer.vocab_size}")

    # A text can run out of pairs before the vocabulary is full. Forty
    # characters cannot produce 500 distinct merges, and the loop stops
    # rather than inventing tokens nothing will ever use.
    small = Tokenizer().train("ab", vocab_size=500)
    check("training stops when the text runs out of pairs",
          small.vocab_size < 500, f"got {small.vocab_size}")
    check("a tokenizer that stopped early still round trips",
          small.decode(small.encode("abab")) == "abab")

    try:
        Tokenizer().train(text, vocab_size=100)
        check("a vocabulary below 256 is refused", False)
    except ValueError:
        check("a vocabulary below 256 is refused", True)

    for probe in [text, "the", "", "unseen words entirely", "héllo → 🙂"]:
        check(f"round trip {probe[:24]!r}",
              tokenizer.decode(tokenizer.encode(probe)) == probe)

    check("encoding shortens the sequence",
          len(tokenizer.encode(text)) < len(text.encode("utf-8")))

    # The cache is a speed trick, so it has to be invisible in the answer.
    fresh = Tokenizer().train(text * 20, vocab_size=270)
    check("the cache does not change the answer",
          tokenizer.encode(text) == fresh.encode(text))

    path = Path(__file__).parent / "_tokenizer_test.json"
    tokenizer.save(path)
    reloaded = Tokenizer.load(path)
    check("a reloaded tokenizer encodes the same",
          reloaded.encode(text) == tokenizer.encode(text))
    check("a reloaded tokenizer has the same vocabulary",
          reloaded.vocab_size == tokenizer.vocab_size)
    path.unlink()


# -------------------------------------------------------------------- model

def test_model():
    section("model")

    config = Config(vocab_size=64, block_size=16, n_embd=32, n_head=4,
                    n_layer=2)
    check("head size divides out", config.head_size == 8)

    try:
        Config(n_embd=10, n_head=3)
        check("uneven heads are refused", False)
    except ValueError:
        check("uneven heads are refused", True)

    torch.manual_seed(1337)
    model = Quill(config)

    B, T = 2, 16
    idx = torch.randint(config.vocab_size, (B, T))
    targets = torch.randint(config.vocab_size, (B, T))

    logits, loss = model(idx, targets)
    check("logits are batch by time by vocab",
          tuple(logits.shape) == (B, T, config.vocab_size),
          f"got {tuple(logits.shape)}")
    check("loss is a single number", loss.shape == torch.Size([]))

    expected = math.log(config.vocab_size)
    check("an untrained loss is near log of the vocabulary size",
          abs(loss.item() - expected) < 0.6,
          f"got {loss.item():.3f}, expected near {expected:.3f}")

    logits, none_loss = model(idx)
    check("no targets means no loss", none_loss is None)

    try:
        model(torch.randint(config.vocab_size, (1, config.block_size + 1)))
        check("too many tokens is refused", False)
    except ValueError:
        check("too many tokens is refused", True)

    check("the model has parameters", model.n_parameters() > 0)

    bigram = Bigram(config)
    logits, _ = bigram(idx, targets)
    check("the bigram scores every token",
          tuple(logits.shape) == (B, T, config.vocab_size))


def test_causality():
    """The one bug that never announces itself."""
    section("the future stays hidden")

    config = Config(vocab_size=32, block_size=8, n_embd=16, n_head=2,
                    n_layer=2)
    torch.manual_seed(1337)
    model = Quill(config)
    model.eval()

    idx = torch.randint(config.vocab_size, (1, 8))

    with torch.no_grad():
        original, _ = model(idx)

        # Change the very last token. Every position before it must predict
        # exactly what it predicted before. If any of them move, the model
        # is reading ahead, and a model that reads ahead scores a wonderful
        # loss and generates nothing.
        changed = idx.clone()
        changed[0, -1] = (changed[0, -1] + 1) % config.vocab_size
        after, _ = model(changed)

    check("changing the last token leaves earlier predictions alone",
          torch.allclose(original[:, :-1], after[:, :-1], atol=1e-6))

    with torch.no_grad():
        changed_middle = idx.clone()
        changed_middle[0, 4] = (changed_middle[0, 4] + 1) % config.vocab_size
        after_middle, _ = model(changed_middle)

    check("changing a middle token leaves everything before it alone",
          torch.allclose(original[:, :4], after_middle[:, :4], atol=1e-6))
    check("changing a middle token does move what comes after",
          not torch.allclose(original[:, 4:], after_middle[:, 4:], atol=1e-6))


# --------------------------------------------------------------------- data

def test_data():
    section("data")

    tokens = torch.arange(1000)
    train_data, val_data = split(tokens, train_fraction=0.9)
    check("the split adds back up",
          len(train_data) + len(val_data) == len(tokens))
    check("the split is 90 percent", len(train_data) == 900)
    check("validation follows training in the file",
          val_data[0].item() == 900)

    generator = torch.Generator().manual_seed(1337)
    x, y = get_batch(tokens, block_size=8, batch_size=4, generator=generator)

    check("a batch is batch size by block size", tuple(x.shape) == (4, 8))
    check("targets are the same shape", tuple(y.shape) == (4, 8))
    check("targets are the inputs shifted by one",
          torch.equal(y[:, :-1], x[:, 1:]))

    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    a, _ = get_batch(tokens, 8, 4, generator=g1)
    b, _ = get_batch(tokens, 8, 4, generator=g2)
    check("the same seed gives the same batch", torch.equal(a, b))


# ----------------------------------------------------------------- sampling

def test_sampling():
    section("sampling")

    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0]])

    kept = top_k_filter(logits, k=2)
    check("top_k keeps exactly k", (kept > float("-inf")).sum().item() == 2)
    check("top_k keeps the largest", kept[0, 1].item() == 5.0)
    check("top_k rules out the smallest", kept[0, 0].item() == float("-inf"))
    check("top_k with k past the vocabulary changes nothing",
          torch.equal(top_k_filter(logits, k=99), logits))
    check("top_k of None changes nothing",
          torch.equal(top_k_filter(logits, k=None), logits))

    config = Config(vocab_size=32, block_size=8, n_embd=16, n_head=2,
                    n_layer=1)
    torch.manual_seed(1337)
    model = Quill(config)

    idx = torch.zeros((1, 1), dtype=torch.long)
    out = generate(model, idx, max_new_tokens=20,
                   generator=torch.Generator().manual_seed(7))
    check("generate adds the tokens asked for", out.shape[1] == 21)
    check("generate keeps what it started with", out[0, 0].item() == 0)
    check("every token is in the vocabulary",
          bool((out < config.vocab_size).all()))

    again = generate(model, idx, max_new_tokens=20,
                     generator=torch.Generator().manual_seed(7))
    check("the same seed generates the same text", torch.equal(out, again))

    # Past the block size, so the window has to slide.
    long_out = generate(model, idx, max_new_tokens=30,
                        generator=torch.Generator().manual_seed(7))
    check("generating past the block size does not fail",
          long_out.shape[1] == 31)


def test_learning():
    """Prove the loop can actually learn something."""
    section("it learns")

    config = Config(vocab_size=16, block_size=8, n_embd=32, n_head=4,
                    n_layer=2)
    torch.manual_seed(1337)
    model = Quill(config)

    # A sequence with an obvious pattern: every token is followed by the
    # next number, wrapping round. A model that learns anything at all will
    # get this, and one that is wired up wrongly will not.
    data = torch.arange(16).repeat(200)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(1337)

    x, y = get_batch(data, 8, 32, generator=generator)
    _, first = model(x, y)

    for _ in range(200):
        x, y = get_batch(data, 8, 32, generator=generator)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    check("the loss falls a long way on a learnable pattern",
          loss.item() < first.item() / 4,
          f"from {first.item():.3f} to {loss.item():.3f}")
    check("the loss is far below an untrained guess",
          loss.item() < math.log(16) / 3, f"got {loss.item():.3f}")


def test_cross_entropy():
    section("cross entropy")

    # One prediction, and the model is certain and right.
    logits = torch.tensor([[[10.0, 0.0, 0.0, 0.0]]])
    targets = torch.tensor([[0]])
    check("confident and right scores near zero",
          cross_entropy(logits, targets).item() < 0.001)

    targets = torch.tensor([[1]])
    check("confident and wrong scores badly",
          cross_entropy(logits, targets).item() > 9.0)

    flat = torch.zeros(1, 1, 4)
    check("an even guess scores the log of the vocabulary size",
          abs(cross_entropy(flat, torch.tensor([[0]])).item()
              - math.log(4)) < 1e-5)


def main():
    print("quill checks")

    test_tokenizer()
    test_model()
    test_causality()
    test_data()
    test_sampling()
    test_cross_entropy()
    test_learning()

    print(f"\n{PASSED} passed, {len(FAILED)} failed")
    for name in FAILED:
        print(f"  failed: {name}")

    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
