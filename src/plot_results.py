import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plot_mnist(metrics_path, reinit_path, output_path):
    metrics = load_json(metrics_path)
    reinit = load_json(reinit_path)

    remaining = []
    accuracy = []
    for row in metrics["round_metrics"]:
        mask = row["mask"]
        remaining.append(100.0 * mask["active"] / mask["total"])
        accuracy.append(100.0 * row["final_test_accuracy"])

    reinit_mask = reinit["mask"]
    reinit_remaining = 100.0 * reinit_mask["active"] / reinit_mask["total"]
    reinit_accuracy = 100.0 * reinit["epochs"][-1]["test_accuracy"]

    plt.figure(figsize=(7, 4.5))
    plt.plot(remaining, accuracy, marker="o", label="Original initialization")
    plt.scatter(
        [reinit_remaining],
        [reinit_accuracy],
        marker="x",
        s=90,
        label="Same mask, new initialization",
    )
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("Weights remaining (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("MNIST MLP iterative magnitude pruning")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_gpt(metrics_path, reinit_path, output_path):
    metrics = load_json(metrics_path)
    reinit = load_json(reinit_path)

    remaining = []
    validation_loss = []
    for row in metrics["round_metrics"]:
        mask = row["mask"]
        remaining.append(100.0 * mask["active"] / mask["total"])
        validation_loss.append(row["validation_loss"])

    reinit_mask = reinit["mask"]
    reinit_remaining = 100.0 * reinit_mask["active"] / reinit_mask["total"]
    reinit_loss = reinit["validation_loss"]

    plt.figure(figsize=(7, 4.5))
    plt.plot(remaining, validation_loss, marker="o", label="Original initialization")
    plt.scatter(
        [reinit_remaining],
        [reinit_loss],
        marker="x",
        s=90,
        label="Same mask, new initialization",
    )
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("Weights remaining (%)")
    plt.ylabel("Validation cross-entropy")
    plt.title("Character-level mini GPT iterative magnitude pruning")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Plot pruning curves from saved metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument(
        "--mnist-metrics",
        type=Path,
        default=Path("results/lottery_deep_simple/lottery_metrics.json"),
    )
    parser.add_argument(
        "--mnist-reinit",
        type=Path,
        default=Path("results/lottery_deep_simple/random_reinit_final_mask_metrics.json"),
    )
    parser.add_argument(
        "--gpt-metrics",
        type=Path,
        default=Path("results/gpt_lottery_practical/gpt_lottery_metrics.json"),
    )
    parser.add_argument(
        "--gpt-reinit",
        type=Path,
        default=Path("results/gpt_lottery_practical/gpt_reinit_baseline_metrics.json"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mnist_path = args.output_dir / "mnist_pruning_curve.png"
    gpt_path = args.output_dir / "gpt_pruning_curve.png"

    plot_mnist(args.mnist_metrics, args.mnist_reinit, mnist_path)
    plot_gpt(args.gpt_metrics, args.gpt_reinit, gpt_path)

    print(f"Saved figure: {mnist_path}")
    print(f"Saved figure: {gpt_path}")


if __name__ == "__main__":
    main()
