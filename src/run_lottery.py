import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim

from masks import apply_masks, create_full_masks, mask_stats, prune_by_magnitude
from model import DenseMNISTNet
from train_dense import build_loaders, evaluate, get_device, set_seed, state_dict_to_cpu
from train_masked import train_one_masked_epoch


def train_ticket(initial_state, masks, train_loader, test_loader, args, device):
    """Reset to the initial weights, apply the current mask, and train."""
    model = DenseMNISTNet().to(device)
    model.load_state_dict(initial_state)
    apply_masks(model, masks)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    epoch_metrics = []

    for epoch in range(1, args.epochs_per_round + 1):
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

        epoch_metrics.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_accuracy": test_accuracy,
            }
        )

        print(
            f"  Epoch {epoch:02d} | "
            f"loss={train_loss:.4f} | "
            f"test_accuracy={test_accuracy:.4f}",
            flush=True,
        )

    return model, epoch_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Run iterative magnitude pruning on MNIST.")
    parser.add_argument("--dense-checkpoint", type=Path, default=Path("results/dense_mnist.pt"))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs-per-round", type=int, default=5)
    parser.add_argument("--prune-fraction", type=float, default=0.2)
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

    mask_model = DenseMNISTNet()
    masks = create_full_masks(mask_model)

    all_metrics = {
        "model": "DenseMNISTNet",
        "source_initialization": str(args.dense_checkpoint),
        "seed": args.seed,
        "rounds": args.rounds,
        "epochs_per_round": args.epochs_per_round,
        "prune_fraction": args.prune_fraction,
        "round_metrics": [],
    }

    print(f"Device: {device}", flush=True)
    print(
        "Each pruning round resets to the same initial weights and uses a sparser mask.",
        flush=True,
    )

    for round_index in range(args.rounds + 1):
        stats_before = mask_stats(masks)

        print(
            f"\nRound {round_index:02d} | "
            f"{stats_before['active']}/{stats_before['total']} active weights | "
            f"sparsity={stats_before['sparsity']:.2%}",
            flush=True,
        )

        model, epoch_metrics = train_ticket(
            initial_state,
            masks,
            train_loader,
            test_loader,
            args,
            device,
        )

        trained_state = state_dict_to_cpu(model.state_dict())
        final_accuracy = epoch_metrics[-1]["test_accuracy"]

        round_metrics = {
            "round": round_index,
            "mask": stats_before,
            "epochs": epoch_metrics,
            "final_test_accuracy": final_accuracy,
        }
        all_metrics["round_metrics"].append(round_metrics)

        round_checkpoint = {
            "initial_state_dict": state_dict_to_cpu(initial_state),
            "trained_state_dict": trained_state,
            "masks": state_dict_to_cpu(masks),
            "metrics": round_metrics,
        }

        round_path = args.results_dir / f"lottery_round_{round_index:02d}.pt"
        torch.save(round_checkpoint, round_path)
        print(f"  Saved round checkpoint: {round_path}", flush=True)

        if round_index == args.rounds:
            break

        masks = prune_by_magnitude(trained_state, masks, args.prune_fraction)
        stats_after = mask_stats(masks)

        print(
            f"  Pruning -> {stats_after['active']}/{stats_after['total']} active weights | "
            f"sparsity={stats_after['sparsity']:.2%}",
            flush=True,
        )

    metrics_path = args.results_dir / "lottery_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    final_path = args.results_dir / "lottery_final.pt"
    final_checkpoint = {
        "initial_state_dict": state_dict_to_cpu(initial_state),
        "trained_state_dict": trained_state,
        "masks": state_dict_to_cpu(masks),
        "metrics": all_metrics,
    }
    torch.save(final_checkpoint, final_path)

    print(f"\nSaved metrics: {metrics_path}", flush=True)
    print(f"Saved final checkpoint: {final_path}", flush=True)


if __name__ == "__main__":
    main()
