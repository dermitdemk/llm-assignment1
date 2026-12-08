"""Implement target construction and one optimizer update, then run the trainer."""
import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """
    # Everything except the last token is input; everything except the first is
    # the token that has to follow it. Slicing keeps dtype, device and order and
    # needs no copy: inputs[i, t] and targets[i, t] come from the same window.
    inputs = windows[:, :-1]    # [B, T]   token read at each position
    targets = windows[:, 1:]    # [B, T]   the token that comes next
    return inputs, targets


def train_step(model, optimizer, x, y, precision_context):
    """TODO 5: perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """
    model.train()                      # training behaviour for every submodule
    optimizer.zero_grad(set_to_none=True)  # gradients accumulate otherwise

    with precision_context:            # autocast forward (bf16 on GPU)
        _, loss = model(x, y)

    if not torch.isfinite(loss):
        raise FloatingPointError(f"training loss is not finite: {loss.item()}")

    loss.backward()

    # One norm over all parameters, clamped to 1.0. The returned value is the
    # norm *before* clipping, so a log value above 1.0 means clipping happened.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError(f"gradient norm is not finite: {grad_norm.item()}")

    optimizer.step()                   # the caller sets the learning rate

    return loss.item(), grad_norm.item()


if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)
