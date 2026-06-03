import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from masks import apply_masks
from model import DenseMNISTNet


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_test_loader(data_dir, batch_size):
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an MNIST checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/dense_mnist.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()

    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = DenseMNISTNet().to(device)
    model.load_state_dict(checkpoint["trained_state_dict"])
    if "masks" in checkpoint:
        apply_masks(model, checkpoint["masks"])

    test_loader = build_test_loader(args.data_dir, args.batch_size)
    accuracy = evaluate(model, test_loader, device)

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
