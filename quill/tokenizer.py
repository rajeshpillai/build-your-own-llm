"""Byte pair encoding, written from scratch.

A model works on numbers, not on text. Something has to turn one into the
other, and that something is the tokenizer.

The obvious choices are both bad. One number per character gives you a tiny
vocabulary and very long sequences. One number per word gives you short
sequences and a vocabulary that never stops growing, because there is always
another word you have not seen.

Byte pair encoding sits between them. Start with bytes, so nothing can ever
fail to encode. Then find the pair of symbols that occurs most often, and
give that pair a number of its own. Repeat until the vocabulary is the size
you asked for.

Common words end up as one token. Rare words end up as a few pieces. Text you
have never seen still encodes, because bytes always work.
"""

import json
import re

# Text is split on this before anything else happens, and merges are only
# ever found inside one piece. So a token can be " the", but no token can
# ever span the gap between "the" and "cat".
#
# The three alternatives are: a word with the space in front of it, some
# punctuation with the space in front of it, and any run of whitespace that
# neither of those picked up. Between them they match every character, which
# is what makes the split reversible by simply joining the pieces back up.
#
# Two things come out of splitting first. The vocabulary stops wasting
# entries on pairs that straddle a space, and encode stays fast, because its
# inner loop runs over one short word instead of over the whole book.
CHUNK_PATTERN = re.compile(r" ?\w+| ?[^\s\w]+|\s+")


def split_chunks(text):
    """Break text into the pieces that merges are allowed to happen inside.

    text  the text to split

    Joining the result back together gives the original text exactly.
    """
    return CHUNK_PATTERN.findall(text)


def count_pairs(chunks, counts=None):
    """Count how often each neighbouring pair appears across chunks.

    chunks  a list of lists of token numbers
    counts  an existing dict to add into, or None to start a new one

    Returns a dict from pair to count. In [1, 2, 1, 2, 3] the pair (1, 2)
    appears twice, and (2, 1) and (2, 3) appear once each.

    zip(ids, ids[1:]) is the whole trick. It walks a list beside itself,
    shifted by one, so each step hands you a symbol and the one after it.
    """
    counts = {} if counts is None else counts
    for ids in chunks:
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, new_id):
    """Replace every occurrence of pair in ids with the single token new_id.

    ids     a list of token numbers
    pair    the two numbers to look for, as a tuple
    new_id  the number that replaces them

    This is the step that makes the sequence shorter. Every time the pair is
    found, two symbols become one.

    The loop walks the list by hand instead of using a slice, because after a
    match we have to move on by two positions rather than by one. That is
    also why an overlapping match cannot confuse it.
    """
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    """Turns text into token numbers, and token numbers back into text.

    Two things are learned during training and nothing else:

      merges  a dict from a pair of tokens to the token that replaces it,
              in the order the pairs were learned. Order matters, because a
              later merge can only happen once an earlier one has.
      vocab   a dict from a token number to the bytes it stands for. This is
              what decode reads.
    """

    def __init__(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        # Encoding the same word twice always gives the same answer, and a
        # book is mostly the same few thousand words over and over. So we
        # remember each one the first time we see it.
        #
        # This is the difference between tokenizing the dataset in seconds
        # and tokenizing it over lunch. It is not a trick; it is the reason
        # splitting into chunks was worth doing at all.
        self._cache = {}

    def train(self, text, vocab_size, verbose=False):
        """Learn merges from text until the vocabulary reaches vocab_size.

        text        the training text
        vocab_size  how many tokens to end up with, at least 256
        verbose     print each merge as it is learned

        We start at 256 because every byte value is already a token. Each
        merge adds exactly one more, so the number of merges we need is
        vocab_size minus 256.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256, one per byte")

        chunks = [list(c.encode("utf-8")) for c in split_chunks(text)]
        n_merges = vocab_size - 256

        for i in range(n_merges):
            counts = count_pairs(chunks)
            if not counts:
                break

            best = max(counts, key=counts.get)
            new_id = 256 + i

            chunks = [merge(ids, best, new_id) for ids in chunks]
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

            if verbose and (i + 1) % 50 == 0:
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                print(f"  merge {i + 1:5d} of {n_merges}   {piece!r}"
                      f"   seen {counts[best]:,} times")

        return self

    def _encode_chunk(self, ids):
        """Apply every merge we know to one chunk, in the order we learned.

        ids  the bytes of one chunk, as a list of numbers

        We pick the pair with the *lowest* merge number each time round, not
        the commonest one. Merges were learned in an order, and a later merge
        can depend on an earlier one having already happened. Applying them
        out of order would produce tokens that training never saw.
        """
        while len(ids) >= 2:
            counts = count_pairs([ids])
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))

            if pair not in self.merges:
                break

            ids = merge(ids, pair, self.merges[pair])

        return ids

    def encode(self, text):
        """Turn text into a list of token numbers.

        text  the text to encode

        Split first, encode each piece, then join. The split is what keeps
        this fast: the loop inside _encode_chunk runs over one short word,
        however long the text is.
        """
        out = []
        for chunk in split_chunks(text):
            if chunk not in self._cache:
                raw = list(chunk.encode("utf-8"))
                self._cache[chunk] = self._encode_chunk(raw)
            out.extend(self._cache[chunk])
        return out

    def decode(self, ids):
        """Turn a list of token numbers back into text.

        ids  the token numbers

        Look each number up, join the bytes, and decode once at the end.
        Decoding each token on its own would break, because one character
        can be spread across two tokens.

        errors="replace" stops a half finished generation from crashing the
        sampler. A model stopped part way through a story can end on half a
        character, and printing that is better than raising.
        """
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    @property
    def vocab_size(self):
        return len(self.vocab)

    def save(self, path):
        """Write the merges to a JSON file.

        The vocabulary is not saved. It is rebuilt from the merges on load,
        because the merges are the real learned thing and a saved vocabulary
        that disagreed with them would be a bug nobody could see.
        """
        data = {"merges": [[list(p), i] for p, i in self.merges.items()]}
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)

        tokenizer = cls()
        for pair, new_id in data["merges"]:
            pair = tuple(pair)
            tokenizer.merges[pair] = new_id
            tokenizer.vocab[new_id] = (
                tokenizer.vocab[pair[0]] + tokenizer.vocab[pair[1]]
            )
        return tokenizer
