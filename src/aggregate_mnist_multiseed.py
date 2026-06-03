import argparse
import csv
import json
import statistics
from pathlib import Path


def read_records(path):
    records = []
    with Path(path).open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            records.append(
                {
                    "method": row["method"],
                    "seed": int(row["seed"]),
                    "round": int(row["round"]),
                    "weights_remaining_percent": float(row["weights_remaining_percent"]),
                    "sparsity": float(row["sparsity"]),
                    "test_accuracy": float(row["test_accuracy"]),
                }
            )
    return records


def write_csv(path, rows):
    if not rows:
        return

    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(records):
    summary = []
    methods = sorted({record["method"] for record in records})
    rounds = sorted({record["round"] for record in records})

    for method in methods:
        for round_index in rounds:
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


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate MNIST multi-seed records.")
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/mnist"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for path in args.records:
        records.extend(read_records(path))

    records.sort(key=lambda row: (row["method"], row["seed"], row["round"]))
    summary = summarize(records)

    seeds = sorted({record["seed"] for record in records})
    output = {
        "experiment": "mnist_multiseed_lottery_ticket_aggregated",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "records": records,
        "summary": summary,
    }

    metrics_path = args.output_dir / "metrics.json"
    records_path = args.output_dir / "per_seed.csv"
    summary_path = args.output_dir / "summary.csv"

    metrics_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_csv(records_path, records)
    write_csv(summary_path, summary)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved records: {records_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
