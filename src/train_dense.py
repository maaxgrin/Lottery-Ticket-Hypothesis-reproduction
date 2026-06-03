import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DenseMNISTNet, count_parameters


def set_seed(seed):
    """Make runs more reproducible."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    """Select the best available PyTorch device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def state_dict_to_cpu(state_dict):
    """Move a state dictionary to CPU for portable checkpoints."""
    return {name: value.detach().cpu().clone() for name, value in state_dict.items()}


def build_loaders(data_dir, batch_size):
    """Build MNIST train and test data loaders."""
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches=None):
    """Train for one epoch."""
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
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_examples += images.size(0)

    return total_loss / total_examples


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    """Compute classification accuracy."""
    model.eval()
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


def parse_args():
    parser = argparse.ArgumentParser(description="Train the dense MNIST model.")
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

    train_loader, test_loader = build_loaders(args.data_dir, args.batch_size)

    model = DenseMNISTNet().to(device)
    initial_state = state_dict_to_cpu(copy.deepcopy(model.state_dict()))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    metrics = {
        "model": "DenseMNISTNet",
        "parameters": count_parameters(model),
        "seed": args.seed,
        "epochs": [],
    }

    print(f"Device: {device}")
    print(f"Trainable parameters: {metrics['parameters']}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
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
        "initial_state_dict": initial_state,
        "trained_state_dict": state_dict_to_cpu(model.state_dict()),
        "metrics": metrics,
    }

    checkpoint_path = args.results_dir / "dense_mnist.pt"
    metrics_path = args.results_dir / "dense_mnist_metrics.json"

    torch.save(checkpoint, checkpoint_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
