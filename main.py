#!/usr/bin/env python3
"""quill — a small language model, written from scratch.

Four commands, in the order you would run them:

    python main.py tokenizer    train the tokenizer on the dataset slice
    python main.py tokens       turn the whole slice into token numbers
    python main.py train        train the model
    python main.py sample       generate a story from the trained model

Run download.py first. Everything here needs the slice.
"""

import argparse
import sys
from pathlib import Path

import torch

from quill.data import (SLICE_PATH, TOKENIZER_PATH, TOKENS_PATH, load_tokens,
                        split, tokenize_dataset)
from quill.model import Config, Quill
from quill.sample import sample_text
from quill.tokenizer import Tokenizer
from quill.train import train

HERE = Path(__file__).parent
MODEL_PATH = HERE / "data" / "quill.pt"

# How much of the slice the tokenizer learns from. It does not need all of
# it. The commonest pairs in two megabytes are the commonest pairs in sixty,
# and training on all of it would cost half an hour to learn the same merges.
TOKENIZER_SAMPLE_BYTES = 2_000_000

VOCAB_SIZE = 1024


def cmd_tokenizer(args):
    text = SLICE_PATH.read_text(encoding="utf-8")[:TOKENIZER_SAMPLE_BYTES]
    print(f"training on {len(text):,} characters, to {args.vocab_size} tokens")

    tokenizer = Tokenizer().train(text, args.vocab_size, verbose=True)
    tokenizer.save(TOKENIZER_PATH)

    ids = tokenizer.encode(text[:100_000])
    ratio = len(text[:100_000].encode("utf-8")) / len(ids)

    print(f"\nsaved {TOKENIZER_PATH}")
    print(f"  vocabulary     {tokenizer.vocab_size}")
    print(f"  bytes a token {ratio:.2f}")


def cmd_tokens(args):
    tokenizer = Tokenizer.load(TOKENIZER_PATH)
    print(f"tokenizing {SLICE_PATH.name}, this takes a few minutes")

    tokens = tokenize_dataset(tokenizer)
    print(f"saved {TOKENS_PATH}")
    print(f"  tokens {len(tokens):,}")


def cmd_train(args):
    tokenizer = Tokenizer.load(TOKENIZER_PATH)
    tokens = load_tokens()
    train_data, val_data = split(tokens)

    config = Config(vocab_size=tokenizer.vocab_size,
                    block_size=args.block_size,
                    n_embd=args.n_embd,
                    n_head=args.n_head,
                    n_layer=args.n_layer)

    torch.manual_seed(args.seed)
    model = Quill(config)

    history = train(model, train_data, val_data,
                    max_steps=args.steps,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    eval_every=args.eval_every,
                    seed=args.seed)

    torch.save({"config": vars(config), "state": model.state_dict()},
               MODEL_PATH)
    print(f"\nsaved {MODEL_PATH}")

    print("\n" + "-" * 60)
    print(sample_text(model, tokenizer, max_new_tokens=250, seed=args.seed))
    print("-" * 60)

    return history


def cmd_sample(args):
    tokenizer = Tokenizer.load(TOKENIZER_PATH)

    saved = torch.load(MODEL_PATH, weights_only=False)
    config = Config(**saved["config"])
    model = Quill(config)
    model.load_state_dict(saved["state"])

    text = sample_text(model, tokenizer,
                       prompt=args.prompt,
                       max_new_tokens=args.tokens,
                       temperature=args.temperature,
                       top_k=args.top_k,
                       seed=args.seed)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tokenizer", help="train the tokenizer")
    p.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    p.set_defaults(run=cmd_tokenizer)

    p = sub.add_parser("tokens", help="tokenize the whole slice")
    p.set_defaults(run=cmd_tokens)

    p = sub.add_parser("train", help="train the model")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-embd", type=int, default=192)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(run=cmd_train)

    p = sub.add_parser("sample", help="generate from the trained model")
    p.add_argument("--prompt", default="")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(run=cmd_sample)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
