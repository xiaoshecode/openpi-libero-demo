"""Report task and overall success for the 10-task, five-state LIBERO-Spatial protocol."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def score(path):
    with path.open() as stream:
        if path.suffix == ".csv":
            rows = list(csv.DictReader(stream))
        else:
            rows = [json.loads(line) for line in stream if line.strip()]
    outcomes = defaultdict(dict)
    for row in rows:
        task = int(row["task_id"] if "task_id" in row else row["task"])
        trial = int(row["initial_state"] if "initial_state" in row else row["trial"])
        val = row["success"]
        if val not in ("0", "1", False, True):
            raise ValueError("Expected a Boolean or 0/1 outcome")
        if (int(row["seed"]) != 7 or row.get("suite", "libero_spatial") != "libero_spatial"
                or task not in range(10) or trial not in range(5) or trial in outcomes[task]):
            raise ValueError(f"Unexpected or duplicate task/state {task}/{trial}")
        outcomes[task][trial] = int(val)
    if len(rows) != 50:
        raise ValueError(f"Expected 50 distinct episodes, found {len(rows)}")
    total = 0
    for task, trials in sorted(outcomes.items()):
        successful = sum(trials.values())
        total += successful
        print(f"Task {task:02d}  {successful}/5  {successful/5:.0%}")
    print(f"Total    {total}/50  {total/50:.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "results/episodes.csv")
    score(parser.parse_args().path)
