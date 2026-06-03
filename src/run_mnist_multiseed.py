import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import torch
from torch import nn, optim

from masks import apply_masks, create_full_masks, mask_stats, prune_by_magnitude
from model import DenseMNISTNet, count_parameters
from train_dense import build_loaders, evaluate, get_device, set_seed, state_dict_to_cpu
from train_masked import train_one_masked_epoch


def capture_rng_state():
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])


def parse_int_list(text):
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def train_masked_model(initial_state, masks, train_loader, test_loader, args, device):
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

    return model, epoch_metrics


def train_reinit_baseline(masks, train_loader, test_loader, args, device, seed, round_index):
    reinit_seed = args.reinit_seed_offset + seed * 100 + round_index
    set_seed(reinit_seed)

    model = DenseMNISTNet().to(device)
    random_initial_state = state_dict_to_cpu(model.state_dict())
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

    return {
        "seed": reinit_seed,
        "initial_state_dict": random_initial_state,
        "trained_state_dict": state_dict_to_cpu(model.state_dict()),
        "epochs": epoch_metrics,
        "final_test_accuracy": epoch_metrics[-1]["test_accuracy"],
    }


def summarize(records, selected_rounds):
    summary = []
    methods = sorted({record["method"] for record in records})

    for method in methods:
        for round_index in selected_rounds:
            group = [
                record for record in records
                if record["method"] == method and record["round"] == round_index
            ]
            if not group:
                continue

            accuracies = [record["test_accuracy"] for record in group]
            first = group[0]
            std = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
            summary.append(
                {
                    "method": method,
                    "round": round_index,
                    "weights_remaining_percent": first["weights_remaining_percent"],
                    "sparsity": first["sparsity"],
                    "mean_accuracy": statistics.mean(accuracies),
                    "min_accuracy": min(accuracies),
                    "max_accuracy": max(accuracies),
                    "std_accuracy": std,
                    "n": len(accuracies),
                }
            )

    return summary


def write_csv(path, rows):
    if not rows:
        return

    fieldnames = list(rows[0])
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a multi-seed MNIST lottery-ticket experiment."
    )
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--rounds", type=int, default=18)
    parser.add_argument("--selected-rounds", type=str, default="0,3,7,12,15,18")
    parser.add_argument("--epochs-per-round", type=int, default=5)
    parser.add_argument("--prune-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/mnist"))
    parser.add_argument("--reinit-seed-offset", type=int, default=100_000)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--save-checkpoints", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = parse_int_list(args.seeds)
    selected_rounds = parse_int_list(args.selected_rounds)
    selected_round_set = set(selected_rounds)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    records = []
    seed_metrics = []

    print(f"Device: {device}", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    print(f"Selected rounds: {selected_rounds}", flush=True)

    for seed in seeds:
        print(f"\nSeed {seed}", flush=True)
        set_seed(seed)

        train_loader, test_loader = build_loaders(args.data_dir, args.batch_size)

        initial_model = DenseMNISTNet()
        initial_state = state_dict_to_cpu(initial_model.state_dict())
        masks = create_full_masks(initial_model)

        seed_result_dir = args.results_dir / f"seed_{seed}"
        if args.save_checkpoints:
            seed_result_dir.mkdir(parents=True, exist_ok=True)

        per_seed = {
            "seed": seed,
            "parameters": count_parameters(initial_model),
            "round_metrics": [],
            "reinit_metrics": [],
        }

        for round_index in range(args.rounds + 1):
            stats = mask_stats(masks)
            weights_remaining = 100.0 * stats["active"] / stats["total"]

            print(
                f"  Round {round_index:02d} | "
                f"remaining={weights_remaining:.2f}% | "
                f"sparsity={stats['sparsity']:.2%}",
                flush=True,
            )

            model, epoch_metrics = train_masked_model(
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
                "seed": seed,
                "round": round_index,
                "mask": stats,
                "weights_remaining_percent": weights_remaining,
                "epochs": epoch_metrics,
                "final_test_accuracy": final_accuracy,
            }
            per_seed["round_metrics"].append(round_metrics)

            if round_index in selected_round_set:
                records.append(
                    {
                        "method": "ticket",
                        "seed": seed,
                        "round": round_index,
                        "weights_remaining_percent": weights_remaining,
                        "sparsity": stats["sparsity"],
                        "test_accuracy": final_accuracy,
                    }
                )

                rng_state = capture_rng_state()
                reinit = train_reinit_baseline(
                    masks,
                    train_loader,
                    test_loader,
                    args,
                    device,
                    seed,
                    round_index,
                )
                restore_rng_state(rng_state)
                per_seed["reinit_metrics"].append(
                    {
                        "seed": seed,
                        "round": round_index,
                        "reinit_seed": reinit["seed"],
                        "mask": stats,
                        "weights_remaining_percent": weights_remaining,
                        "epochs": reinit["epochs"],
                        "final_test_accuracy": reinit["final_test_accuracy"],
                    }
                )
                records.append(
                    {
                        "method": "reinit",
                        "seed": seed,
                        "round": round_index,
                        "weights_remaining_percent": weights_remaining,
                        "sparsity": stats["sparsity"],
                        "test_accuracy": reinit["final_test_accuracy"],
                    }
                )

                print(
                    f"    ticket={final_accuracy:.4f} | "
                    f"reinit={reinit['final_test_accuracy']:.4f}",
                    flush=True,
                )

                if args.save_checkpoints:
                    ticket_path = seed_result_dir / f"ticket_round_{round_index:02d}.pt"
                    reinit_path = seed_result_dir / f"reinit_round_{round_index:02d}.pt"
                    torch.save(
                        {
                            "initial_state_dict": state_dict_to_cpu(initial_state),
                            "trained_state_dict": trained_state,
                            "masks": state_dict_to_cpu(masks),
                            "metrics": round_metrics,
                        },
                        ticket_path,
                    )
                    torch.save(
                        {
                            "initial_state_dict": reinit["initial_state_dict"],
                            "trained_state_dict": reinit["trained_state_dict"],
                            "masks": state_dict_to_cpu(masks),
                            "metrics": per_seed["reinit_metrics"][-1],
                        },
                        reinit_path,
                    )

            if round_index == args.rounds:
                break

            masks = prune_by_magnitude(trained_state, masks, args.prune_fraction)

        seed_metrics.append(per_seed)

    summary = summarize(records, selected_rounds)

    output = {
        "experiment": "mnist_multiseed_lottery_ticket",
        "seeds": seeds,
        "selected_rounds": selected_rounds,
        "rounds": args.rounds,
        "epochs_per_round": args.epochs_per_round,
        "prune_fraction": args.prune_fraction,
        "records": records,
        "summary": summary,
        "seed_metrics": seed_metrics,
    }

    metrics_path = args.results_dir / "metrics.json"
    records_csv = args.results_dir / "per_seed.csv"
    summary_csv = args.results_dir / "summary.csv"

    metrics_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_csv(records_csv, records)
    write_csv(summary_csv, summary)

    print(f"\nSaved metrics: {metrics_path}", flush=True)
    print(f"Saved records: {records_csv}", flush=True)
    print(f"Saved summary: {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
