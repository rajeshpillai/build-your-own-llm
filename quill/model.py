"""quill, a small transformer.

Read this file from the bottom up if you want the shape of it. Quill is a
stack of Blocks. A Block is attention followed by a small neural network.
Attention is a weighted average, and the weights are worked out from the
tokens themselves.

Three letters run through every shape in this file:

    B   batch     how many sequences we are doing at once
    T   time      how many tokens are in each sequence
    C   channels  how many numbers we carry per token

A tensor of shape B by T by C holds B sequences, each T tokens long, each
token described by C numbers. Almost every line below either keeps that shape
or says clearly which part of it changed.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F


class Config:
    """Every number that decides how big quill is.

    vocab_size  how many different tokens exist, set by the tokenizer
    block_size  how many tokens the model can look back over
    n_embd      the C in B by T by C, the numbers carried per token
    n_head      how many attention heads run side by side
    n_layer     how many blocks are stacked
    """

    def __init__(self, vocab_size=1024, block_size=128, n_embd=192,
                 n_head=6, n_layer=4):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer

        if n_embd % n_head != 0:
            raise ValueError("n_embd must divide evenly into n_head heads")

    @property
    def head_size(self):
        return self.n_embd // self.n_head


class Bigram(nn.Module):
    """The counting table from section 1, built as a neural network instead.

    config  a Config, though only vocab_size is used here

    There is one layer and it is a lookup table. Row number 40 holds the
    scores for whatever comes after token 40. That is exactly what the
    counting table held. The difference is that this one is learned rather
    than counted, and section 3 shows the two arriving at the same answer.
    """

    def __init__(self, config):
        super().__init__()
        self.table = nn.Embedding(config.vocab_size, config.vocab_size)

        # Start the table small, the same way Quill does.
        #
        # PyTorch's default for an Embedding is a normal distribution with a
        # standard deviation of one, and that matters here in a way you can
        # measure. Those larger starting numbers make the first loss about
        # 7.46 rather than 6.93, which is the log of the vocabulary size.
        #
        # An untrained model should score the log of the vocabulary size. If
        # it scores higher, the weights started too large — which is exactly
        # the check the cross entropy lecture describes, and it would be an
        # odd course that taught that check and then failed it.
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """Score every possible next token, for every position.

        idx      the input tokens, shape B by T
        targets  the correct next tokens, shape B by T, or None when sampling

        Returns the logits and the loss. Logits come out as B by T by vocab
        size: one score per possible token, at every position, in every
        sequence.
        """
        logits = self.table(idx)

        if targets is None:
            return logits, None

        return logits, cross_entropy(logits, targets)


def cross_entropy(logits, targets):
    """Score how wrong the model was, in one number.

    logits   the model's scores, shape B by T by vocab size
    targets  the correct tokens, shape B by T

    F.cross_entropy wants the predictions flat: one row per prediction, not
    one row per sequence. So we fold the batch and time axes together. B by T
    by vocab becomes B times T, by vocab, and the targets flatten to match.

    The number that comes back is the average negative log probability of the
    right answer. A model that guesses uniformly scores the natural log of
    the vocabulary size, which is a useful thing to know before you train:
    if the loss does not beat that, nothing has been learned.
    """
    B, T, vocab_size = logits.shape
    return F.cross_entropy(logits.view(B * T, vocab_size), targets.view(B * T))


class Head(nn.Module):
    """One head of self-attention.

    config  a Config

    Every token produces three vectors:

        query  what am I looking for
        key    what do I have to offer
        value  what I will pass on if you pick me

    A token's query is compared against every earlier token's key. That gives
    a weight per earlier token. The output is those tokens' values, averaged
    with those weights.
    """

    def __init__(self, config):
        super().__init__()
        head_size = config.head_size

        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)

        # A lower triangular square of ones. Row t has ones in the first
        # t + 1 places, which is exactly "everything up to and including me".
        # register_buffer saves it with the model without making it a weight
        # that training would try to change.
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("mask", mask)

    def forward(self, x):
        """x comes in as B by T by C and leaves as B by T by head size."""
        B, T, C = x.shape

        k = self.key(x)      # B by T by head size
        q = self.query(x)    # B by T by head size

        # Compare every query against every key. Transposing the last two
        # axes of k turns B by T by head size into B by head size by T, so
        # the multiply gives B by T by T: one weight per pair of positions.
        #
        # Dividing by the square root of the head size keeps those numbers
        # small. Without it the softmax below turns almost one-hot and each
        # token attends to exactly one other, which barely learns.
        weights = q @ k.transpose(-2, -1) * self.head_size ** -0.5

        # Hide the future. Anything above the diagonal becomes negative
        # infinity, and softmax turns negative infinity into zero. A token
        # predicting what comes next must not be shown what comes next.
        weights = weights.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)

        v = self.value(x)    # B by T by head size
        return weights @ v   # B by T by head size

    @property
    def head_size(self):
        return self.key.out_features


class MultiHeadAttention(nn.Module):
    """Several heads of attention, running side by side.

    config  a Config

    One head learns one kind of relationship. Six smaller heads can learn six
    at once, and it costs the same arithmetic as one big one because each
    head is correspondingly narrower.

    Their outputs are laid next to each other and then mixed by one more
    linear layer, so the block after this sees them combined rather than as
    six separate reports.
    """

    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList(Head(config) for _ in range(config.n_head))
        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x):
        """x comes in as B by T by C and leaves as B by T by C.

        Each head returns B by T by head size. Joining n_head of them along
        the last axis gives B by T by n_head times head size, and n_head
        times head size is C. That is why n_embd has to divide evenly.
        """
        joined = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.proj(joined)


class FeedForward(nn.Module):
    """A small neural network, applied to each token on its own.

    config  a Config

    Attention moves information between tokens. It does not do much *with*
    it. This is where a token gets to think about what it just gathered.

    The middle layer is four times wider than the input. That factor is from
    the original transformer paper and it is kept here because it works, not
    because there is a derivation for it.
    """

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
        )

    def forward(self, x):
        """x comes in as B by T by C and leaves as B by T by C."""
        return self.net(x)


class Block(nn.Module):
    """Attention, then thinking. This is the piece that gets stacked.

    config  a Config

    Two details in forward matter more than the layers do.

    The x plus is a residual connection. Each layer changes x a little
    instead of replacing it, so a gradient has a short path back to the
    start. Stack six blocks without this and the loss barely moves.

    The norm comes before the layer, not after. That is the arrangement that
    trains reliably, and it is what GPT-2 onwards use.
    """

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffwd = FeedForward(config)

    def forward(self, x):
        """x comes in as B by T by C and leaves as B by T by C."""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class Quill(nn.Module):
    """The whole model.

    config  a Config

    Tokens come in as numbers. They are looked up in an embedding table, told
    where they are in the sequence, passed through the stack of blocks, and
    turned back into one score per possible next token.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)

        self.blocks = nn.Sequential(
            *[Block(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Start the weights small and random.

        PyTorch's defaults are fine for a shallow network. For a stack of
        blocks a normal distribution with a standard deviation of 0.02 is
        what GPT-2 uses, and it makes the first few hundred training steps
        noticeably steadier.
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """Run the model.

        idx      the input tokens, shape B by T
        targets  the correct next tokens, shape B by T, or None when sampling

        Returns the logits, shape B by T by vocab size, and the loss.
        """
        B, T = idx.shape

        if T > self.config.block_size:
            raise ValueError(f"{T} tokens is past the block size")

        # Two embeddings are added together. One says what the token is, the
        # other says where it is. Attention has no sense of order on its own,
        # so without the second one the model reads a sentence as a bag of
        # words.
        tok = self.token_embedding(idx)                      # B by T by C
        pos = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok + pos                                        # B by T by C

        x = self.blocks(x)                                   # B by T by C
        x = self.ln_f(x)                                     # B by T by C
        logits = self.head(x)                          # B by T by vocab size

        if targets is None:
            return logits, None

        return logits, cross_entropy(logits, targets)

    def n_parameters(self):
        """Count every number the model will learn."""
        return sum(p.numel() for p in self.parameters())
