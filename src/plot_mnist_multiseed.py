import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "ticket": "Ticket",
    "reinit": "Same mask, new init",
}

METHOD_COLORS = {
    "ticket": "#1f77b4",
    "reinit": "#ff7f0e",
}


def load_summary(path):
    rows = []
    with Path(path).open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "method": row["method"],
                    "round": int(row["round"]),
                    "weights_remaining_percent": float(row["weights_remaining_percent"]),
                    "mean_accuracy": float(row["mean_accuracy"]),
                    "min_accuracy": float(row["min_accuracy"]),
                    "max_accuracy": float(row["max_accuracy"]),
                    "std_accuracy": float(row["std_accuracy"]),
                    "n": int(row["n"]),
                }
            )
    return rows


def grouped_by_method(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    for method_rows in grouped.values():
        method_rows.sort(key=lambda row: row["weights_remaining_percent"], reverse=True)
    return grouped


def plot_band(rows, output_path, band):
    grouped = grouped_by_method(rows)

    plt.figure(figsize=(7.2, 4.8))
    for method in ["ticket", "reinit"]:
        method_rows = grouped.get(method, [])
        if not method_rows:
            continue

        x = [row["weights_remaining_percent"] for row in method_rows]
        mean = [100.0 * row["mean_accuracy"] for row in method_rows]

        if band == "std":
            lower = [
                100.0 * (row["mean_accuracy"] - row["std_accuracy"])
                for row in method_rows
            ]
            upper = [
                100.0 * (row["mean_accuracy"] + row["std_accuracy"])
                for row in method_rows
            ]
            band_label = "mean ± std"
        else:
            lower = [100.0 * row["min_accuracy"] for row in method_rows]
            upper = [100.0 * row["max_accuracy"] for row in method_rows]
            band_label = "min-max"

        color = METHOD_COLORS[method]
        plt.plot(x, mean, marker="o", color=color, label=METHOD_LABELS[method])
        plt.fill_between(x, lower, upper, color=color, alpha=0.18, label=f"{METHOD_LABELS[method]} {band_label}")

    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("Weights remaining (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("MNIST MLP multi-seed iterative magnitude pruning")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def rows_by_round(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["round"], {})[row["method"]] = row
    return dict(sorted(grouped.items()))


def plot_grouped_bars(rows, output_path, error_type):
    grouped = rows_by_round(rows)
    rounds = list(grouped)
    labels = [
        f"{grouped[round_index]['ticket']['weights_remaining_percent']:.2f}%"
        for round_index in rounds
    ]

    x = np.arange(len(rounds))
    width = 0.36

    plt.figure(figsize=(9.5, 5.2))

    for offset, method in [(-width / 2, "ticket"), (width / 2, "reinit")]:
        method_rows = [grouped[round_index][method] for round_index in rounds]
        means = np.array([100.0 * row["mean_accuracy"] for row in method_rows])

        if error_type == "std":
            errors = np.array([100.0 * row["std_accuracy"] for row in method_rows])
            yerr = errors
            title_suffix = "mean ± std"
        else:
            mins = np.array([100.0 * row["min_accuracy"] for row in method_rows])
            maxs = np.array([100.0 * row["max_accuracy"] for row in method_rows])
            yerr = np.vstack([means - mins, maxs - means])
            title_suffix = "mean with min-max"

        plt.bar(
            x + offset,
            means,
            width,
            yerr=yerr,
            capsize=5,
            color=METHOD_COLORS[method],
            alpha=0.86,
            edgecolor="black",
            linewidth=0.5,
            label=METHOD_LABELS[method],
        )

    plt.ylim(70, 100)
    plt.xticks(x, labels)
    plt.xlabel("Weights remaining")
    plt.ylabel("Test accuracy (%)")
    plt.title(f"MNIST MLP multi-seed pruning summary ({title_suffix})")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=False,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Plot multi-seed MNIST pruning curves.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/mnist/summary.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/mnist"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_summary(args.summary)
    minmax_path = args.output_dir / "curve_minmax.png"
    std_path = args.output_dir / "curve_std.png"
    bars_minmax_path = args.output_dir / "bars_minmax.png"
    bars_std_path = args.output_dir / "bars_std.png"

    plot_band(rows, minmax_path, band="minmax")
    plot_band(rows, std_path, band="std")
    plot_grouped_bars(rows, bars_minmax_path, error_type="minmax")
    plot_grouped_bars(rows, bars_std_path, error_type="std")

    print(f"Saved figure: {minmax_path}")
    print(f"Saved figure: {std_path}")
    print(f"Saved figure: {bars_minmax_path}")
    print(f"Saved figure: {bars_std_path}")


if __name__ == "__main__":
    main()
