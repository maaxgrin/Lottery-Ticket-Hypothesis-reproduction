import argparse
import json
from pathlib import Path

import torch

from gpt_model import CharacterGPT
from gpt_utils import build_char_loaders, evaluate_gpt_loss, train_gpt_iterations
from masks import apply_masks, mask_stats
from train_dense import get_device, set_seed, state_dict_to_cpu


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a mini-GPT lottery mask against a new random initialization."
    )
    parser.add_argument("--lottery-checkpoint", type=Path, required=True)
    parser.add_argument("--text-path", type=Path, default=Path("data/gpt/input.txt"))
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--train-fraction", type=float, default=0.9)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--results-dir", type=Path, default=Path("results/gpt_lottery"))
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    checkpoint = torch.load(args.lottery_checkpoint, map_location="cpu")
    config = checkpoint["config"]
    masks = checkpoint["masks"]
    stats = mask_stats(masks)

    train_loader, val_loader, vocab = build_char_loaders(
        args.text_path,
        block_size=config["block_size"],
        batch_size=args.batch_size,
        train_fraction=args.train_fraction,
    )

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
        iterations=args.iterations,
        log_interval=args.log_interval,
    )
    val_loss = evaluate_gpt_loss(model, val_loader, device, max_batches=args.eval_batches)

    metrics = {
        "model": "CharacterGPT",
        "baseline": "same_mask_random_reinitialization",
        "source_mask": str(args.lottery_checkpoint),
        "seed": args.seed,
        "config": config,
        "mask": stats,
        "iterations": args.iterations,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "train_logs": train_logs,
    }

    checkpoint_out = {
        "initial_state_dict": random_initial_state,
        "trained_state_dict": state_dict_to_cpu(model.state_dict()),
        "masks": state_dict_to_cpu(masks),
        "config": config,
        "vocab": vocab,
        "metrics": metrics,
    }

    checkpoint_path = args.results_dir / "gpt_reinit_baseline.pt"
    metrics_path = args.results_dir / "gpt_reinit_baseline_metrics.json"
    torch.save(checkpoint_out, checkpoint_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Device: {device}", flush=True)
    print(
        "Random reinit baseline | "
        f"{stats['active']}/{stats['total']} active weights | "
        f"sparsity={stats['sparsity']:.2%}",
        flush=True,
    )
    print(f"train_loss={train_loss:.4f} | validation_loss={val_loss:.4f}", flush=True)
    print(f"Saved checkpoint: {checkpoint_path}", flush=True)
    print(f"Saved metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
