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
                    "mean_validation_loss": float(row["mean_validation_loss"]),
                    "min_validation_loss": float(row["min_validation_loss"]),
                    "max_validation_loss": float(row["max_validation_loss"]),
                    "std_validation_loss": float(row["std_validation_loss"]),
                    "n": int(row["n"]),
                }
            )
    return rows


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

    figure_width = max(9.5, 0.62 * len(rounds))
    plt.figure(figsize=(figure_width, 5.4))

    for offset, method in [(-width / 2, "ticket"), (width / 2, "reinit")]:
        method_rows = [grouped[round_index][method] for round_index in rounds]
        means = np.array([row["mean_validation_loss"] for row in method_rows])

        if error_type == "std":
            yerr = np.array([row["std_validation_loss"] for row in method_rows])
            title_suffix = "mean ± std"
        else:
            mins = np.array([row["min_validation_loss"] for row in method_rows])
            maxs = np.array([row["max_validation_loss"] for row in method_rows])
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

    if len(labels) > 10:
        plt.xticks(x, labels, rotation=45, ha="right", fontsize=8)
    else:
        plt.xticks(x, labels)
    plt.xlabel("Weights remaining")
    plt.ylabel("Validation cross-entropy")
    plt.title(f"Character-level mini GPT pruning summary ({title_suffix})")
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


def plot_lines(rows, output_path, band):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    for method_rows in grouped.values():
        method_rows.sort(key=lambda row: row["weights_remaining_percent"], reverse=True)

    plt.figure(figsize=(7.2, 4.8))
    for method in ["ticket", "reinit"]:
        method_rows = grouped.get(method, [])
        if not method_rows:
            continue

        x = [row["weights_remaining_percent"] for row in method_rows]
        mean = [row["mean_validation_loss"] for row in method_rows]

        if band == "std":
            lower = [
                row["mean_validation_loss"] - row["std_validation_loss"]
                for row in method_rows
            ]
            upper = [
                row["mean_validation_loss"] + row["std_validation_loss"]
                for row in method_rows
            ]
        else:
            lower = [row["min_validation_loss"] for row in method_rows]
            upper = [row["max_validation_loss"] for row in method_rows]

        color = METHOD_COLORS[method]
        plt.plot(x, mean, marker="o", color=color, label=METHOD_LABELS[method])
        plt.fill_between(x, lower, upper, color=color, alpha=0.18)

    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("Weights remaining (%)")
    plt.ylabel("Validation cross-entropy")
    plt.title("Character-level mini GPT multi-seed pruning")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Plot multi-seed mini-GPT pruning results.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/gpt/summary.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/gpt"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_summary(args.summary)
    bars_minmax_path = args.output_dir / "bars_minmax.png"
    bars_std_path = args.output_dir / "bars_std.png"
    line_minmax_path = args.output_dir / "curve_minmax.png"
    line_std_path = args.output_dir / "curve_std.png"

    plot_grouped_bars(rows, bars_minmax_path, error_type="minmax")
    plot_grouped_bars(rows, bars_std_path, error_type="std")
    plot_lines(rows, line_minmax_path, band="minmax")
    plot_lines(rows, line_std_path, band="std")

    print(f"Saved figure: {bars_minmax_path}")
    print(f"Saved figure: {bars_std_path}")
    print(f"Saved figure: {line_minmax_path}")
    print(f"Saved figure: {line_std_path}")


if __name__ == "__main__":
    main()
