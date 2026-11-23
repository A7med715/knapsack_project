"""Read the original knapsack tables and the fixed experiment CSV."""

import re
from pathlib import Path

import pandas as pd



def number(value):
    """Convert a CSV number such as 12.0 to an integer."""
    return int(round(float(value)))


def values_from_array(text):
    """Read numbers stored as text, for example '[4 8 12 2 9]'."""
    return [number(value) for value in re.findall(r"-?\d+(?:\.\d+)?", str(text))]


def read_original_instances(folder):
    """Load the original weights, prices, capacities, and recorded 0-1 answers."""
    folder = Path(folder)
    instances = []

    old_file = folder / "knapsack_5_items.csv"
    old_data = pd.read_csv(old_file, encoding="utf-8-sig")
    for row_number, row in enumerate(old_data.to_dict("records"), start=1):
        instances.append({
            "instance_id": f"old_{row_number:05d}",
            "source_dataset": old_file.name,
            "weights": values_from_array(row["Weights"]),
            "values": values_from_array(row["Prices"]),
            "capacity": number(row["Capacity"]),
            "known_01_solution": values_from_array(row["Best picks"])
            if pd.notna(row["Best picks"]) else None,
            "known_01_value": number(row["Best price"]),
        })

    new_file = folder / "knapsack_5_items_new.csv"
    new_data = pd.read_csv(new_file, encoding="utf-8-sig")
    for row_number, row in enumerate(new_data.to_dict("records"), start=1):
        instances.append({
            "instance_id": f"new_{row_number:05d}",
            "source_dataset": new_file.name,
            "weights": [number(row[f"W{i}"]) for i in range(1, 6)],
            "values": [number(row[f"P{i}"]) for i in range(1, 6)],
            "capacity": number(row["Capacity"]),
            "known_01_solution": [number(row[f"BP{i}"]) for i in range(1, 6)],
            "known_01_value": number(row["Best price"]),
        })

    return instances


def read_weight_references(folder):
    """Keep the old helper name, now returning original source weights."""
    return [
        (row["instance_id"], row["source_dataset"], row["weights"])
        for row in read_original_instances(folder)
    ]


def load_experiment_dataset(file_path):
    """Load the fixed experimental CSV into dictionaries for GA and MA."""
    data = pd.read_csv(file_path, encoding="utf-8-sig")
    instances = []
    for row in data.to_dict("records"):
        item_count = number(row["item_count"]) if "item_count" in row else 5
        instance = {
            "instance_id": row["instance_id"],
            "source_dataset": row["source_dataset"],
            "weights": [number(row[f"weight_{i}"]) for i in range(1, item_count + 1)],
            "values": [number(row[f"value_{i}"]) for i in range(1, item_count + 1)],
            "capacity": number(row["capacity"]),
        }

        if "item_source_1" in row:
            instance["item_sources"] = [row[f"item_source_{i}"] for i in range(1, item_count + 1)]
            instance["instance_type"] = row["instance_type"]
            instance["source_row"] = number(row["source_row"])
            instance["original_01_solution"] = values_from_array(row["source_01_solution"])
            instance["original_01_value"] = number(row["source_01_value"])
        for variant in ("01", "unbounded"):
            value_key = f"optimal_{variant}_value"
            solution_key = f"optimal_{variant}_solution"
            if value_key in row and pd.notna(row[value_key]):
                instance[value_key] = number(row[value_key])
                instance[solution_key] = values_from_array(row[solution_key])
        instances.append(instance)
    return instances


# Keep the old loader name for the existing knapsack notebook.
load_generated_dataset = load_experiment_dataset


if __name__ == "__main__":
    project_folder = Path(__file__).parent
    original = read_original_instances(project_folder / "data set")
    experiment = load_experiment_dataset(project_folder / "data" / "ga_ma_experiment_instances.csv")
    print(f"Loaded {len(original)} original rows and {len(experiment)} fixed experiment instances.")
