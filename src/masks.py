import torch


def is_masked_parameter(name, parameter):
    """Mask trainable weight matrices, excluding biases and normalization vectors."""
    return parameter.requires_grad and name.endswith("weight") and parameter.ndim > 1


def create_full_masks(model):
    """Create an all-one mask for each prunable parameter."""
    masks = {}
    for name, parameter in model.named_parameters():
        if is_masked_parameter(name, parameter):
            masks[name] = torch.ones_like(parameter, device="cpu")
    return masks


def clone_masks(masks):
    """Clone masks without sharing tensor storage."""
    return {name: mask.detach().cpu().clone() for name, mask in masks.items()}


@torch.no_grad()
def apply_masks(model, masks):
    """Set masked weights to zero in-place."""
    for name, parameter in model.named_parameters():
        if name in masks:
            mask = masks[name].to(parameter.device)
            parameter.mul_(mask)


@torch.no_grad()
def apply_masks_to_gradients(model, masks):
    """Set masked gradients to zero before the optimizer step."""
    for name, parameter in model.named_parameters():
        if name in masks and parameter.grad is not None:
            mask = masks[name].to(parameter.grad.device)
            parameter.grad.mul_(mask)


def prune_by_magnitude(state_dict, masks, prune_fraction):
    """Prune the smallest active weights in each layer by magnitude."""
    if not 0.0 <= prune_fraction < 1.0:
        raise ValueError("prune_fraction must be in [0, 1).")

    new_masks = clone_masks(masks)

    for name, mask in masks.items():
        weights = state_dict[name].detach().cpu()
        flat_mask = mask.detach().cpu().reshape(-1).clone()
        flat_scores = weights.abs().reshape(-1)

        active_indices = torch.nonzero(flat_mask == 1, as_tuple=False).flatten()
        active_count = active_indices.numel()
        prune_count = int(active_count * prune_fraction)

        if prune_count == 0:
            continue

        active_scores = flat_scores[active_indices]
        smallest_active = torch.topk(active_scores, k=prune_count, largest=False).indices
        prune_indices = active_indices[smallest_active]

        flat_mask[prune_indices] = 0
        new_masks[name] = flat_mask.reshape(mask.shape)

    return new_masks


def mask_stats(masks):
    """Return active, pruned, and total parameter counts for a mask dictionary."""
    active = 0
    total = 0

    for mask in masks.values():
        mask_cpu = mask.detach().cpu()
        active += int(mask_cpu.sum().item())
        total += mask_cpu.numel()

    pruned = total - active
    sparsity = pruned / total if total else 0.0

    return {
        "active": active,
        "total": total,
        "pruned": pruned,
        "sparsity": sparsity,
    }
