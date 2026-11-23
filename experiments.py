"""Run repeatable GA and MA comparisons and save their results as CSV."""

import csv
import statistics
from pathlib import Path

from genetic import run_ga
from knapsack import calculate_value, calculate_weight, exact_solution, is_valid_solution
from memetic import run_ma


def run_comparison(instance, variant, runs=20, seed=25025,
                   population_size=30, generations=50,
                   mutation_rate=0.08, local_search_budget=15):
    """Run both algorithms on the same instance with paired random seeds."""
    weights = instance["weights"]
    values = instance["values"]
    capacity = instance["capacity"]
    _, optimal_value = exact_solution(weights, values, capacity, variant)
    stored_optimal = instance.get(f"optimal_{'01' if variant == '0-1' else 'unbounded'}_value")
    if stored_optimal is not None and stored_optimal != optimal_value:
        raise ValueError(f"Stored {variant} optimum does not match exact solver for {instance['instance_id']}")
    rows = []

    for run_number in range(runs):
        run_seed = seed + run_number
        ga_result = run_ga(
            weights, values, capacity, variant,
            population_size=population_size,
            generations=generations,
            mutation_rate=mutation_rate,
            seed=run_seed,
        )
        ma_result = run_ma(
            weights, values, capacity, variant,
            population_size=population_size,
            generations=generations,
            mutation_rate=mutation_rate,
            local_search_budget=local_search_budget,
            seed=run_seed,
        )

        for algorithm, result in (("GA", ga_result), ("MA", ma_result)):
            if not is_valid_solution(result["solution"], weights, capacity, variant):
                raise ValueError(f"{algorithm} returned an infeasible solution for {instance['instance_id']}")
            if result["weight"] != calculate_weight(result["solution"], weights):
                raise ValueError(f"{algorithm} reported an incorrect solution weight")
            if result["value"] != calculate_value(result["solution"], values):
                raise ValueError(f"{algorithm} reported an incorrect solution value")
            if result["value"] > optimal_value:
                raise ValueError(f"{algorithm} exceeded the exact optimum for {instance['instance_id']}")
            gap = 0.0
            if optimal_value > 0:
                gap = 100 * (optimal_value - result["value"]) / optimal_value
            rows.append({
                "instance_id": instance.get("instance_id", "example"),
                "source_dataset": instance.get("source_dataset", ""),
                "variant": variant,
                "algorithm": algorithm,
                "run": run_number + 1,
                "seed": run_seed,
                "value": result["value"],
                "weight": result["weight"],
                "capacity": capacity,
                "optimal_value": optimal_value,
                "gap_percent": gap,
                "evaluations": result["evaluations"],
                "local_search_evaluations": result.get("local_search_evaluations", 0),
                "seconds": result["seconds"],
                "solution": " ".join(map(str, result["solution"])),
            })

    return rows


def summarize_results(rows):
    """Calculate easy-to-compare averages for each algorithm."""
    summary = []
    group_keys = []
    for row in rows:
        key = (row["instance_id"], row["variant"], row["algorithm"])
        if key not in group_keys:
            group_keys.append(key)

    for instance_id, variant, algorithm in group_keys:
        selected = [row for row in rows if
                    row["instance_id"] == instance_id
                    and row["algorithm"] == algorithm
                    and row["variant"] == variant]
        if not selected:
            continue
        values = [row["value"] for row in selected]
        times = [row["seconds"] for row in selected]
        evaluations = [row["evaluations"] for row in selected]
        gaps = [row["gap_percent"] for row in selected]
        percentages_of_optimum = [
            100 * row["value"] / row["optimal_value"] if row["optimal_value"] > 0 else 100
            for row in selected
        ]
        summary.append({
            "variant": variant,
            "instance_id": instance_id,
            "algorithm": algorithm,
            "runs": len(selected),
            "best_value": max(values),
            "average_value": statistics.mean(values),
            "worst_value": min(values),
            "value_std_dev": statistics.pstdev(values),
            "average_seconds": statistics.mean(times),
            "average_evaluations": statistics.mean(evaluations),
            "average_gap_percent": statistics.mean(gaps),
            "average_percent_of_optimal": statistics.mean(percentages_of_optimum),
            "success_rate_percent": 100 * sum(
                row["value"] == row["optimal_value"] for row in selected
            ) / len(selected),
        })
    return summary


def save_rows(rows, file_path):
    """Write a list of dictionaries to a CSV file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with file_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    from data_loader import load_experiment_dataset

    project_folder = Path(__file__).parent
    instances = load_experiment_dataset(project_folder / "data" / "ga_ma_experiment_instances.csv")
    all_rows = []

    for example in instances:
        for variant in ("0-1", "unbounded"):
            all_rows.extend(run_comparison(example, variant, runs=20))

    summary = summarize_results(all_rows)
    save_rows(all_rows, project_folder / "results" / "experiment_runs.csv")
    save_rows(summary, project_folder / "results" / "experiment_summary.csv")
    print(f"Saved {len(all_rows)} measured runs across {len(instances)} instances.")
    print("Open visualization.ipynb to create the charts from these experiment results.")
