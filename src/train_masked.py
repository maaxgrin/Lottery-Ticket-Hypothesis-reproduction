import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim

from masks import apply_masks, apply_masks_to_gradients, create_full_masks, mask_stats
from model import DenseMNISTNet
from train_dense import build_loaders, evaluate, get_device, set_seed, state_dict_to_cpu


def train_one_masked_epoch(model, loader, masks, criterion, optimizer, device, max_batches=None):
    """Train for one epoch while keeping masked weights at zero."""
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        apply_masks_to_gradients(model, masks)
        optimizer.step()
        apply_masks(model, masks)

        total_loss += loss.item() * images.size(0)
        total_examples += images.size(0)

    return total_loss / total_examples


def parse_args():
    parser = argparse.ArgumentParser(description="Train MNIST with parameter masks.")
    parser.add_argument("--dense-checkpoint", type=Path, default=Path("results/dense_mnist.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    dense_checkpoint = torch.load(args.dense_checkpoint, map_location="cpu")
    initial_state = dense_checkpoint["initial_state_dict"]

    train_loader, test_loader = build_loaders(args.data_dir, args.batch_size)

    model = DenseMNISTNet().to(device)
    model.load_state_dict(initial_state)

    masks = create_full_masks(model)
    apply_masks(model, masks)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    stats = mask_stats(masks)
    metrics = {
        "model": "DenseMNISTNet",
        "source_initialization": str(args.dense_checkpoint),
        "seed": args.seed,
        "mask": stats,
        "epochs": [],
    }

    print(f"Device: {device}")
    print(
        "Mask: "
        f"{stats['active']}/{stats['total']} active weights "
        f"({stats['sparsity']:.2%} sparsity)"
    )

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_masked_epoch(
            model,
            train_loader,
            masks,
            criterion,
            optimizer,
            device,
            max_batches=args.max_train_batches,
        )
        test_accuracy = evaluate(
            model,
            test_loader,
            device,
            max_batches=args.max_test_batches,
        )

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "test_accuracy": test_accuracy,
        }
        metrics["epochs"].append(epoch_metrics)

        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.4f} | "
            f"test_accuracy={test_accuracy:.4f}"
        )

    checkpoint = {
        "initial_state_dict": state_dict_to_cpu(initial_state),
        "trained_state_dict": state_dict_to_cpu(model.state_dict()),
        "masks": state_dict_to_cpu(masks),
        "metrics": metrics,
    }

    checkpoint_path = args.results_dir / "masked_mnist_full_mask.pt"
    metrics_path = args.results_dir / "masked_mnist_full_mask_metrics.json"

    torch.save(checkpoint, checkpoint_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
