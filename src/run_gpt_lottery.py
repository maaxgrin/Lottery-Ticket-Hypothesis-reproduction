import argparse
import copy
import json
from pathlib import Path

import torch

from gpt_model import CharacterGPT
from gpt_utils import build_char_loaders, evaluate_gpt_loss, train_gpt_iterations
from masks import apply_masks, create_full_masks, mask_stats, prune_by_magnitude
from model import count_parameters
from train_dense import get_device, set_seed, state_dict_to_cpu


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
    val_loss = evaluate_gpt_loss(model, val_loader, device, max_batches=args.eval_batches)

    metrics = {
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "train_logs": train_logs,
    }
    return model, metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run iterative magnitude pruning on a character-level mini GPT."
    )
    parser.add_argument("--text-path", type=Path, default=Path("data/gpt/input.txt"))
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iterations-per-round", type=int, default=500)
    parser.add_argument("--prune-fraction", type=float, default=0.2)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--n-embd", type=int, default=100)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--train-fraction", type=float, default=0.9)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path("results/gpt_lottery"))
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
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
    initial_state = state_dict_to_cpu(copy.deepcopy(initial_model.state_dict()))
    masks = create_full_masks(initial_model)

    all_metrics = {
        "model": "CharacterGPT",
        "text_path": str(args.text_path),
        "seed": args.seed,
        "config": config,
        "parameters": count_parameters(initial_model),
        "masked_parameters": mask_stats(masks)["total"],
        "vocab_size": vocab["vocab_size"],
        "train_characters": vocab["train_characters"],
        "val_characters": vocab["val_characters"],
        "rounds": args.rounds,
        "iterations_per_round": args.iterations_per_round,
        "prune_fraction": args.prune_fraction,
        "round_metrics": [],
    }

    print(f"Device: {device}", flush=True)
    print(f"Vocabulary size: {vocab['vocab_size']}", flush=True)
    print(f"Trainable parameters: {all_metrics['parameters']}", flush=True)

    for round_index in range(args.rounds + 1):
        stats = mask_stats(masks)
        print(
            f"\nRound {round_index:02d} | "
            f"{stats['active']}/{stats['total']} active weights | "
            f"sparsity={stats['sparsity']:.2%}",
            flush=True,
        )

        model, round_train_metrics = train_ticket(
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
            "round": round_index,
            "mask": stats,
            "train_loss": round_train_metrics["train_loss"],
            "validation_loss": round_train_metrics["validation_loss"],
            "train_logs": round_train_metrics["train_logs"],
        }
        all_metrics["round_metrics"].append(round_metrics)

        print(
            f"  train_loss={round_metrics['train_loss']:.4f} | "
            f"validation_loss={round_metrics['validation_loss']:.4f}",
            flush=True,
        )

        checkpoint = {
            "initial_state_dict": state_dict_to_cpu(initial_state),
            "trained_state_dict": trained_state,
            "masks": state_dict_to_cpu(masks),
            "config": config,
            "vocab": vocab,
            "metrics": round_metrics,
        }
        round_path = args.results_dir / f"gpt_lottery_round_{round_index:02d}.pt"
        torch.save(checkpoint, round_path)
        print(f"  Saved round checkpoint: {round_path}", flush=True)

        if round_index == args.rounds:
            break

        masks = prune_by_magnitude(trained_state, masks, args.prune_fraction)

    metrics_path = args.results_dir / "gpt_lottery_metrics.json"
    final_path = args.results_dir / "gpt_lottery_final.pt"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    torch.save(
        {
            "initial_state_dict": state_dict_to_cpu(initial_state),
            "trained_state_dict": trained_state,
            "masks": state_dict_to_cpu(masks),
            "config": config,
            "vocab": vocab,
            "metrics": all_metrics,
        },
        final_path,
    )

    print(f"\nSaved metrics: {metrics_path}", flush=True)
    print(f"Saved final checkpoint: {final_path}", flush=True)


if __name__ == "__main__":
    main()
