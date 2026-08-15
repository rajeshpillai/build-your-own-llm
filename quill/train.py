"""The training loop.

Four lines do the learning and everything else in this file is measurement.
Predict, score, work out which way each weight should move, move it.
"""

import math
import time

import torch

from .data import get_batch


@torch.no_grad()
def estimate_loss(model, datasets, block_size, batch_size, n_batches=50,
                  generator=None):
    """Measure the loss on each dataset, averaged over several batches.

    model       the model to measure
    datasets    a dict of name to token tensor, such as train and val
    block_size  the sequence length to measure at
    batch_size  how many sequences per batch
    n_batches   how many batches to average over
    generator   a torch.Generator, so the measurement can be repeated

    Returns a dict of name to loss.

    Averaging is the point. The loss on any single batch bounces around by a
    tenth or more, so reading one batch and calling it progress is a good way
    to convince yourself of an improvement that is not there.

    Two things make this a measurement rather than a training step. no_grad
    stops PyTorch tracking the operations, and eval mode tells any layer that
    behaves differently during training to stop. Neither matters much for a
    model this simple, and both matter enormously the moment you add dropout
    and forget one of them.
    """
    out = {}
    model.eval()

    for name, data in datasets.items():
        losses = torch.zeros(n_batches)
        for i in range(n_batches):
            x, y = get_batch(data, block_size, batch_size,
                             generator=generator)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()

    model.train()
    return out


def learning_rate_at(step, max_steps, peak=3e-4, warmup=100):
    """Work out the learning rate for a given step.

    step       which step we are on
    max_steps  how many steps the run will do in total
    peak       the highest the learning rate gets
    warmup     how many steps to spend climbing to the peak

    Two phases. Climb straight up for the first warmup steps, then follow a
    cosine curve down to nearly nothing.

    The warmup is there because the weights start random. Taking a full sized
    step in a random direction on step one can put the model somewhere it
    takes hundreds of steps to climb out of. The decay is there because
    finishing with small steps settles into a minimum rather than bouncing
    around inside it.
    """
    if step < warmup:
        return peak * (step + 1) / warmup

    progress = (step - warmup) / max(1, max_steps - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(model, train_data, val_data, max_steps=6000, batch_size=32,
          learning_rate=1e-3, eval_every=500, seed=1337, log=print):
    """Train the model and return the history of losses.

    model          the model to train
    train_data     tokens to learn from
    val_data       tokens to measure against, never learned from
    max_steps      how many optimizer steps to take
    batch_size     how many sequences per step
    learning_rate  the peak learning rate
    eval_every     how often to stop and measure
    seed           fixes the batches and the initial weights
    log            where to print progress

    Returns a list of (step, train loss, val loss).

    AdamW is the optimizer. It keeps a running estimate of the size of each
    weight's gradient and scales that weight's step accordingly, so a weight
    with consistently tiny gradients still moves. Plain gradient descent with
    one learning rate for every weight trains this model too, and it takes a
    great deal longer.

    The defaults are the run the course films. Measured on 12 CPU cores on
    2026-08-14:

        step     0   train 6.9831   val 6.9822
        step  3000   train 1.9009   val 1.9333
        step  5999   train 1.7243   val 1.7643

    Forty three minutes. Note how close the two columns stay: 0.04 apart at
    the end. The model is nowhere near memorising 18 million tokens, so this
    run is short on time rather than short on data, and the honest way to
    improve it is more steps rather than a cleverer model.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    block_size = model.config.block_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    log(f"parameters   {model.n_parameters():,}")
    log(f"train tokens {len(train_data):,}")
    log(f"val tokens   {len(val_data):,}")
    log("")

    history = []
    started = time.time()

    for step in range(max_steps):
        if step % eval_every == 0 or step == max_steps - 1:
            losses = estimate_loss(
                model,
                {"train": train_data, "val": val_data},
                block_size, batch_size,
                generator=torch.Generator().manual_seed(seed),
            )
            history.append((step, losses["train"], losses["val"]))
            elapsed = time.time() - started
            log(f"step {step:5d}  train {losses['train']:.4f}"
                f"  val {losses['val']:.4f}  {elapsed:6.1f}s")

        lr = learning_rate_at(step, max_steps, peak=learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, block_size, batch_size,
                         generator=generator)

        _, loss = model(x, y)

        # Gradients add up by default, so last step's have to be cleared
        # first. Forget this line and every step is nudged by every step
        # before it, and the loss does something that looks like a bug in
        # the model rather than a missing line in the loop.
        optimizer.zero_grad(set_to_none=True)

        # Work out, for every weight, which way to move it to make the loss
        # smaller. This is the one part of the course PyTorch does for us,
        # and step 17 does it by hand first so it is not a mystery.
        loss.backward()

        # Take the step.
        optimizer.step()

    return history
