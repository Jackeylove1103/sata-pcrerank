"""Recompute the frozen-pool comparisons and unified Qwen P0 costs."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def paired_p(task_differences):
    """Two-sided sign-flip distribution over tasks, including both repeats."""
    distribution = Counter({0: 1})
    for value in task_differences:
        updated = Counter()
        for total, count in distribution.items():
            updated[total + value] += count
            updated[total - value] += count
        distribution = updated
    observed = abs(sum(task_differences))
    extreme = sum(n for score, n in distribution.items() if abs(score) >= observed)
    return Fraction(extreme, sum(distribution.values()))


def main():
    groups = defaultdict(list)
    seen = set()
    for row in rows(DATA / "replay.csv"):
        group = row["model"], row["dataset"], row["tier"]
        key = (*group, row["task"], row["repeat"])
        assert key not in seen
        seen.add(key)
        groups[group].append(row)
    assert len(seen) == 600
    flips = Counter()
    print("model / dataset / tier | B1 | public | PC | PC - public (pp) | exact p")
    for group, runs in sorted(groups.items()):
        per_task = Counter()
        totals = Counter()
        for run in runs:
            base, public, pc = (int(run[key]) for key in
                                ("b1_correct", "public_correct", "pc_correct"))
            per_task[run["task"]] += pc - public
            totals.update(dict(b1=base, public=public, pc=pc,
                               up=int(pc > public), down=int(pc < public)))
        flips.update(totals)
        n = len(runs)
        rates = [f"{100 * totals[arm] / n:.1f}%" for arm in ("b1", "public", "pc")]
        delta = 100 * (totals["pc"] - totals["public"]) / n
        print(" / ".join(group), *rates, f"{delta:.2f}",
              f"{float(paired_p(per_task.values())):.3f}", sep=" | ")
    assert (flips["up"], flips["down"]) == (6, 0)
    for row in rows(DATA / "qwen_p0" / "all_attempt_costs.csv"):
        b1, p0 = float(row["b1_usd"]), float(row["p0_usd"])
        print(f"{row['dataset']} P0 cost vs B1, all attempts: {100*(p0/b1-1):+.1f}%")


if __name__ == "__main__":
    main()
