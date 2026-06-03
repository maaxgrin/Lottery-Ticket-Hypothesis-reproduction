import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import torch

from gpt_model import CharacterGPT
from gpt_utils import build_char_loaders, evaluate_gpt_loss, train_gpt_iterations
from masks import apply_masks, create_full_masks, mask_stats, prune_by_magnitude
from model import count_parameters
from train_dense import get_device, set_seed, state_dict_to_cpu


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


def train_ticket(initial_state, config, masks, train_loader, val_loader, args, device):
    model = CharacterGPT(**config).to(device)
    model.load_state_dict(initial_state)
    apply_masks(model, masks)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_loss, train_logs = train_gpt_iterations(
        model,
        train_loader,
        masks,
        optimizer,
        device,
        iterations=args.iterations_per_round,
        log_interval=args.log_interval,
    )
    validation_loss = evaluate_gpt_loss(
        model,
        val_loader,
        device,
        max_batches=args.eval_batches,
    )

    return model, {
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "train_logs": train_logs,
    }


def train_reinit_baseline(masks, config, train_loader, val_loader, args, device, seed, round_index):
    reinit_seed = args.reinit_seed_offset + seed * 100 + round_index
    set_seed(reinit_seed)

    model = CharacterGPT(**config).to(device)
    random_initial_state = state_dict_to_cpu(model.state_dict())
    apply_masks(model, masks)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_loss, train_logs = train_gpt_iterations(
        model,
        train_loader,
        masks,
        optimizer,
        device,
        iterations=args.iterations_per_round,
        log_interval=args.log_interval,
    )
    validation_loss = evaluate_gpt_loss(
        model,
        val_loader,
        device,
        max_batches=args.eval_batches,
    )

    return {
        "seed": reinit_seed,
        "initial_state_dict": random_initial_state,
        "trained_state_dict": state_dict_to_cpu(model.state_dict()),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "train_logs": train_logs,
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

            losses = [record["validation_loss"] for record in group]
            first = group[0]
            std = statistics.stdev(losses) if len(losses) > 1 else 0.0
            summary.append(
                {
                    "method": method,
                    "round": round_index,
                    "weights_remaining_percent": first["weights_remaining_percent"],
                    "sparsity": first["sparsity"],
                    "mean_validation_loss": statistics.mean(losses),
                    "min_validation_loss": min(losses),
                    "max_validation_loss": max(losses),
                    "std_validation_loss": std,
                    "n": len(losses),
                }
            )

    return summary


def write_csv(path, rows):
    if not rows:
        return

    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a multi-seed lottery-ticket experiment on character-level mini GPT."
    )
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--selected-rounds", type=str, default="0,1,2,3,4,5")
    parser.add_argument("--iterations-per-round", type=int, default=100)
    parser.add_argument("--prune-fraction", type=float, default=0.2)
    parser.add_argument("--text-path", type=Path, default=Path("data/gpt/input.txt"))
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--n-embd", type=int, default=100)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--train-fraction", type=float, default=0.9)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--results-dir", type=Path, default=Path("results/gpt"))
    parser.add_argument("--reinit-seed-offset", type=int, default=200_000)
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

        train_loader, val_loader, vocab = build_char_loaders(
            args.text_path,
            block_size=args.block_size,
            batch_size=args.batch_size,
            train_fraction=args.train_fraction,
        )
        config = {
            "block_size": args.block_size,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "vocab_size": vocab["vocab_size"],
        }

        initial_model = CharacterGPT(**config)
        initial_state = state_dict_to_cpu(initial_model.state_dict())
        masks = create_full_masks(initial_model)

        seed_result_dir = args.results_dir / f"seed_{seed}"
        if args.save_checkpoints:
            seed_result_dir.mkdir(parents=True, exist_ok=True)

        per_seed = {
            "seed": seed,
            "config": config,
            "parameters": count_parameters(initial_model),
            "masked_parameters": mask_stats(masks)["total"],
            "vocab_size": vocab["vocab_size"],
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

            model, ticket_metrics = train_ticket(
                initial_state,
                config,
                masks,
                train_loader,
                val_loader,
                args,
                device,
            )
            trained_state = state_dict_to_cpu(model.state_dict())

            round_metrics = {
                "seed": seed,
                "round": round_index,
                "mask": stats,
                "weights_remaining_percent": weights_remaining,
                "train_loss": ticket_metrics["train_loss"],
                "validation_loss": ticket_metrics["validation_loss"],
                "train_logs": ticket_metrics["train_logs"],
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
                        "validation_loss": ticket_metrics["validation_loss"],
                    }
                )

                rng_state = capture_rng_state()
                reinit = train_reinit_baseline(
                    masks,
                    config,
                    train_loader,
                    val_loader,
                    args,
                    device,
                    seed,
                    round_index,
                )
                restore_rng_state(rng_state)

                reinit_metrics = {
                    "seed": seed,
                    "round": round_index,
                    "reinit_seed": reinit["seed"],
                    "mask": stats,
                    "weights_remaining_percent": weights_remaining,
                    "train_loss": reinit["train_loss"],
                    "validation_loss": reinit["validation_loss"],
                    "train_logs": reinit["train_logs"],
                }
                per_seed["reinit_metrics"].append(reinit_metrics)
                records.append(
                    {
                        "method": "reinit",
                        "seed": seed,
                        "round": round_index,
                        "weights_remaining_percent": weights_remaining,
                        "sparsity": stats["sparsity"],
                        "validation_loss": reinit["validation_loss"],
                    }
                )

                print(
                    f"    ticket_val={ticket_metrics['validation_loss']:.4f} | "
                    f"reinit_val={reinit['validation_loss']:.4f}",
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
                            "config": config,
                            "vocab": vocab,
                            "metrics": round_metrics,
                        },
                        ticket_path,
                    )
                    torch.save(
                        {
                            "initial_state_dict": reinit["initial_state_dict"],
                            "trained_state_dict": reinit["trained_state_dict"],
                            "masks": state_dict_to_cpu(masks),
                            "config": config,
                            "vocab": vocab,
                            "metrics": reinit_metrics,
                        },
                        reinit_path,
                    )

            if round_index == args.rounds:
                break

            masks = prune_by_magnitude(trained_state, masks, args.prune_fraction)

        seed_metrics.append(per_seed)

    summary = summarize(records, selected_rounds)
    output = {
        "experiment": "gpt_multiseed_lottery_ticket",
        "seeds": seeds,
        "selected_rounds": selected_rounds,
        "rounds": args.rounds,
        "iterations_per_round": args.iterations_per_round,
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
