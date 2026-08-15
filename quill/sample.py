"""Getting text out of a trained model.

The model does one thing: given some tokens, score every token that could
come next. Generating is that one thing in a loop, with the chosen token
appended each time round.
"""

import torch
from torch.nn import functional as F


def top_k_filter(logits, k):
    """Keep the k highest scores and rule out everything else.

    logits  the model's scores for the next token, shape B by vocab size
    k       how many to keep

    Everything outside the top k is set to negative infinity, which softmax
    turns into a probability of zero.

    This is the cheap fix for a long tail. A vocabulary of 1024 has hundreds
    of tokens that are each nearly impossible, and there are enough of them
    that one gets drawn more often than you would like. Ruling them out is
    what stops a story wandering into nonsense.

    The cost is real and worth saying: a word that was genuinely the right
    answer but scored eleventh can no longer be chosen at all.
    """
    if k is None or k >= logits.size(-1):
        return logits

    kth_best = torch.topk(logits, k, dim=-1).values[:, -1:]
    return logits.masked_fill(logits < kth_best, float("-inf"))


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None,
             generator=None):
    """Extend idx by max_new_tokens tokens.

    model           a trained Quill
    idx             the tokens to start from, shape B by T
    max_new_tokens  how many to add
    temperature     below 1 makes the model safer, above 1 makes it wilder
    top_k           only consider this many candidates, or None for all
    generator       a torch.Generator, so a sample can be repeated exactly

    Returns idx with the new tokens on the end.

    no_grad wraps the whole thing because we are not learning here. Without
    it PyTorch would build a graph for every token it generates and the
    memory would climb for no reason at all.
    """
    model.eval()
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        # The model can only look back block_size tokens, so once the text
        # is longer than that we feed it the most recent window. This is
        # also why generating gets no slower as the text grows.
        window = idx[:, -block_size:]

        logits, _ = model(window)

        # The model scored every position in the window. Only the last one
        # is a prediction about what comes next; the rest are predictions
        # about tokens we already have. B by T by vocab becomes B by vocab.
        logits = logits[:, -1, :]

        # Dividing by the temperature before the softmax spreads the
        # probabilities out or squashes them together. Small temperature
        # means the biggest score dominates and the model repeats itself.
        # Large temperature flattens everything towards a coin toss.
        logits = logits / temperature
        logits = top_k_filter(logits, top_k)

        probs = F.softmax(logits, dim=-1)

        # Draw from the distribution rather than taking the highest. Always
        # taking the highest gives the same text every time, and it loops.
        next_token = torch.multinomial(probs, num_samples=1,
                                       generator=generator)

        idx = torch.cat([idx, next_token], dim=1)

    return idx


# Every story in TinyStories is separated by this marker on its own line, so
# the sequence "<|endoftext|>\n" is what the model has seen 76,633 times as
# the thing that comes immediately before a story starts.
STORY_BREAK = "<|endoftext|>"


def sample_text(model, tokenizer, prompt="", max_new_tokens=300,
                temperature=0.8, top_k=50, seed=None):
    """Generate text and return it as a string.

    model           a trained Quill
    tokenizer       the Tokenizer the model was trained with
    prompt          text to start from, or empty to start a fresh story
    max_new_tokens  how many tokens to add
    temperature     see generate
    top_k           see generate
    seed            fix this and the same call returns the same story

    A seed is not a nicety here. Every sample quoted in this course is taken
    at a stated seed, so you can run the same line and read the same story.

    Two things happen around the story break, and both are worth knowing
    because the first version of this function got them wrong.

    Starting from a bare newline does not work. Newlines appear inside a
    story as well as before one, and the commonest thing to follow a newline
    in this dataset is the end-of-story marker. So an empty prompt produced a
    marker as its first output. We start from the marker itself instead,
    which is the only unambiguous "a story begins here" signal in the file.

    And we cut at the next marker. The model learned where stories end, so
    letting it run past that point produces the beginning of a second story,
    which reads as the first one losing its thread.
    """
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    start = tokenizer.encode(f"{STORY_BREAK}\n{prompt}")
    idx = torch.tensor([start], dtype=torch.long)

    out = generate(model, idx, max_new_tokens, temperature, top_k, generator)
    text = tokenizer.decode(out[0].tolist())

    # Drop the marker we seeded with, then stop at the next one.
    text = text.split(f"{STORY_BREAK}\n", 1)[-1]
    return text.split(STORY_BREAK)[0].strip()
