"""Getting the dataset into the shape a training loop wants.

Three jobs, in order. Turn the text into tokens once and keep them. Split
those tokens into a training part and a validation part. Then hand out random
batches of them.
"""

from pathlib import Path

import torch

DATA_DIR = Path(__file__).parent.parent / "data"
SLICE_PATH = DATA_DIR / "tinystories-60mb.txt"
TOKENS_PATH = DATA_DIR / "tokens.pt"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"


def tokenize_dataset(tokenizer, text_path=SLICE_PATH, out_path=TOKENS_PATH):
    """Turn the whole text file into one long tensor of token numbers.

    tokenizer  a trained Tokenizer
    text_path  the downloaded slice
    out_path   where to save the result

    This takes a few minutes, so we do it once and save it. Every training
    run after that loads the tensor and starts immediately.

    The tokens are stored as int16 because our vocabulary is 1024 and int16
    holds anything up to 32,767. That is a quarter of the memory of int64,
    which is the difference between the dataset fitting in memory and not.
    """
    text = Path(text_path).read_text(encoding="utf-8")
    ids = tokenizer.encode(text)

    tokens = torch.tensor(ids, dtype=torch.int16)
    torch.save(tokens, out_path)
    return tokens


def load_tokens(path=TOKENS_PATH):
    """Load the saved tokens.

    path  the file written by tokenize_dataset

    They come back as int16 and go out as int64, because the embedding table
    indexes with int64. We store small and use big.
    """
    return torch.load(path).long()


def split(tokens, train_fraction=0.9):
    """Cut the tokens into a training part and a validation part.

    tokens          the whole dataset, as one long tensor
    train_fraction  how much of it to train on

    The cut is at a fixed position rather than at random. Stories are
    contiguous in the file, so slicing at a point keeps whole stories on each
    side. Shuffling tokens first would put the end of a story in training and
    its middle in validation, and the validation loss would then be measuring
    memory rather than generalisation.
    """
    cut = int(len(tokens) * train_fraction)
    return tokens[:cut], tokens[cut:]


def get_batch(data, block_size, batch_size, device="cpu", generator=None):
    """Take a random batch of sequences out of data.

    data        one long tensor of tokens
    block_size  how many tokens are in each sequence
    batch_size  how many sequences to return
    device      where to put the tensors
    generator   a torch.Generator, so a run can be repeated exactly

    Returns two tensors, both shape batch size by block size.

    The second one is the first one shifted along by exactly one token. That
    shift is the whole training signal. At every position the model sees the
    tokens so far in x, and the token that actually came next in y.

    One sequence of 128 tokens is therefore 128 separate predictions, not
    one. That is why a small model on a small dataset still learns quickly.
    """
    high = len(data) - block_size - 1
    starts = torch.randint(high, (batch_size,), generator=generator)

    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])

    return x.to(device), y.to(device)
