"""Optional device-side conditional updates for the trainer's FP32 AdamW."""

import torch


@torch.no_grad()
def masked_adamw_step(optimizer, finite):
    """Keep AdamW state and weights unchanged if any rank had nonfinite gradients.

    Multiplying gradients by zero would still update momentum and apply decay.
    Select the entire update on device instead, preserving PyTorch's state layout.
    """
    for group in optimizer.param_groups:
        if group["amsgrad"] or group["maximize"] or group["differentiable"]:
            raise ValueError("TPU device checks require standard AdamW settings.")
        beta1, beta2 = group["betas"]
        lr = group["lr"]
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            state = optimizer.state[param]
            if not state:
                state["step"] = param.new_zeros((), dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            # Restored AdamW checkpoints keep step scalars on the host.
            previous = state["step"].to(param.device)
            step = previous + 1
            avg, sq = state["exp_avg"], state["exp_avg_sq"]
            new_avg = avg + (grad - avg) * (1 - beta1)
            new_sq = beta2 * sq + (1 - beta2) * grad.square()
            denom = new_sq.sqrt() / (1 - beta2 ** step).sqrt() + group["eps"]
            updated = param * (1 - lr * group["weight_decay"])
            updated = updated - (lr / (1 - beta1 ** step)) * (new_avg / denom)
            param.copy_(torch.where(finite, updated, param))
            avg.copy_(torch.where(finite, new_avg, avg))
            sq.copy_(torch.where(finite, new_sq, sq))
            state["step"] = torch.where(finite, step, previous)
