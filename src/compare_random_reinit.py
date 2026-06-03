import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim

from masks import apply_masks, mask_stats
from model import DenseMNISTNet
from train_dense import build_loaders, evaluate, get_device, set_seed, state_dict_to_cpu
from train_masked import train_one_masked_epoch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a lottery-ticket mask against a new random initialization."
    )
    parser.add_argument("--lottery-checkpoint", type=Path, default=Path("results/lottery_final.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=12345)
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

    lottery_checkpoint = torch.load(args.lottery_checkpoint, map_location="cpu")
    masks = lottery_checkpoint["masks"]
    stats = mask_stats(masks)

    train_loader, test_loader = build_loaders(args.data_dir, args.batch_size)

    model = DenseMNISTNet().to(device)
    random_initial_state = state_dict_to_cpu(model.state_dict())
    apply_masks(model, masks)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    metrics = {
        "model": "DenseMNISTNet",
        "baseline": "same_mask_random_reinitialization",
        "source_mask": str(args.lottery_checkpoint),
        "seed": args.seed,
        "mask": stats,
        "epochs": [],
    }

    print(f"Device: {device}", flush=True)
    print(
        "Random reinit baseline | "
        f"{stats['active']}/{stats['total']} active weights | "
        f"sparsity={stats['sparsity']:.2%}",
        flush=True,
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

        metrics["epochs"].append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_accuracy": test_accuracy,
            }
        )

        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.4f} | "
            f"test_accuracy={test_accuracy:.4f}",
            flush=True,
        )

    checkpoint = {
        "initial_state_dict": random_initial_state,
        "trained_state_dict": state_dict_to_cpu(model.state_dict()),
        "masks": state_dict_to_cpu(masks),
        "metrics": metrics,
    }

    checkpoint_path = args.results_dir / "random_reinit_final_mask.pt"
    metrics_path = args.results_dir / "random_reinit_final_mask_metrics.json"

    torch.save(checkpoint, checkpoint_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved checkpoint: {checkpoint_path}", flush=True)
    print(f"Saved metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
