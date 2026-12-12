"""Success rates of the simulation evaluation, per task, split and policy, with paired comparisons on shared scenes.

    badger sim report --results-dir outputs/sim [--baseline pretrain_all]

Reads every ``<policy>/results-*.jsonl`` under the results directory and writes ``report.json`` and ``report.md``.
Intervals: Wilson 95% per cell; the macro average over tasks (equal weight) gets a stratified bootstrap. Policies are
compared scene by scene: McNemar's discordant counts and a paired bootstrap of the success-rate difference.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

Z95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def read_results(results_dir: Path) -> list[dict[str, Any]]:
    """Every episode row; a scene run twice by one policy keeps its last row."""
    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for path in sorted(Path(results_dir).glob("*/results-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[(row["policy"], row["task"], int(row["episode"]))] = row
    return list(rows.values())


def cell(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    k = sum(bool(r["success"]) for r in rows)
    lo, hi = wilson(k, n)
    steps = [r["first_success_step"] for r in rows if r["success"]]
    return {"n": n, "successes": k, "rate": k / n if n else float("nan"), "ci95": [lo, hi],
            "mean_steps_to_success": float(np.mean(steps)) if steps else None}


def macro(rows: Sequence[Mapping[str, Any]], draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Equal-weight mean of the per-task success rates with a bootstrap that resamples scenes within each task."""
    by_task: dict[str, np.ndarray] = defaultdict(list)  # type: ignore[assignment]
    for row in rows:
        by_task[row["task"]].append(float(bool(row["success"])))
    tasks = {t: np.asarray(v) for t, v in by_task.items()}
    if not tasks:
        return {"rate": float("nan"), "ci95": [float("nan"), float("nan")]}
    rate = float(np.mean([v.mean() for v in tasks.values()]))
    rng = np.random.default_rng(seed)
    boot = np.mean([[rng.choice(v, len(v)).mean() for v in tasks.values()] for _ in range(draws)], axis=1)
    return {"rate": rate, "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


def paired(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """``b`` against ``a`` on the scenes both ran: discordant counts, McNemar p and a paired bootstrap of the difference."""
    index = {(r["task"], int(r["episode"])): bool(r["success"]) for r in a}
    pairs = [(index[(r["task"], int(r["episode"]))], bool(r["success"]), r["task"]) for r in b if (r["task"], int(r["episode"])) in index]
    if not pairs:
        return {"scenes": 0}
    only_a = sum(x and not y for x, y, _ in pairs)
    only_b = sum(y and not x for x, y, _ in pairs)
    by_task: dict[str, list[float]] = defaultdict(list)
    for x, y, task in pairs:
        by_task[task].append(float(y) - float(x))
    diffs = {t: np.asarray(v) for t, v in by_task.items()}
    rng = np.random.default_rng(seed)
    boot = [np.mean([rng.choice(v, len(v)).mean() for v in diffs.values()]) for _ in range(draws)]
    return {"scenes": len(pairs), "only_baseline": only_a, "only_policy": only_b, "mcnemar_p": mcnemar_p(only_a, only_b),
            "macro_difference": float(np.mean([v.mean() for v in diffs.values()])),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


def group(rows: Iterable[Mapping[str, Any]], *keys: str) -> dict[tuple, list[Mapping[str, Any]]]:
    out: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def build_report(rows: Sequence[Mapping[str, Any]], baseline: str | None) -> dict[str, Any]:
    report: dict[str, Any] = {"cells": [], "macro": [], "paired": []}
    for (policy, split, task), members in sorted(group(rows, "policy", "split", "task").items()):
        report["cells"].append({"policy": policy, "split": split, "task": task, **cell(members)})
    for (policy, split), members in sorted(group(rows, "policy", "split").items()):
        report["macro"].append({"policy": policy, "split": split, **macro(members)})
    if baseline is not None:
        by_policy_split = group(rows, "policy", "split")
        for (policy, split), members in sorted(by_policy_split.items()):
            if policy != baseline and (baseline, split) in by_policy_split:
                report["paired"].append({"policy": policy, "baseline": baseline, "split": split,
                                         **paired(by_policy_split[(baseline, split)], members)})
    return report


def markdown(report: Mapping[str, Any]) -> str:
    lines = ["| policy | split | task | success | rate | 95% CI | mean steps to success |", "|---|---|---|---|---|---|---|"]
    for c in report["cells"]:
        steps = "" if c["mean_steps_to_success"] is None else f"{c['mean_steps_to_success']:.0f}"
        lines.append(f"| {c['policy']} | {c['split']} | {c['task']} | {c['successes']}/{c['n']} | {c['rate']:.2f} | "
                     f"{c['ci95'][0]:.2f}-{c['ci95'][1]:.2f} | {steps} |")
    lines += ["", "| policy | split | macro rate | 95% CI |", "|---|---|---|---|"]
    lines += [f"| {m['policy']} | {m['split']} | {m['rate']:.3f} | {m['ci95'][0]:.3f}-{m['ci95'][1]:.3f} |" for m in report["macro"]]
    if report["paired"]:
        lines += ["", "| policy vs baseline | split | scenes | only baseline | only policy | McNemar p | macro diff | 95% CI |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in report["paired"]:
            if p.get("scenes"):
                lines.append(f"| {p['policy']} vs {p['baseline']} | {p['split']} | {p['scenes']} | {p['only_baseline']} | {p['only_policy']} | "
                             f"{p['mcnemar_p']:.3f} | {p['macro_difference']:+.3f} | {p['ci95'][0]:+.3f} to {p['ci95'][1]:+.3f} |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="badger sim report", description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/sim"))
    parser.add_argument("--baseline", default="pretrain_all")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = read_results(args.results_dir)
    if not rows:
        print(f"No results under {args.results_dir}/*/results-*.jsonl")
        return 1
    report = build_report(rows, args.baseline)
    (args.results_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = markdown(report)
    (args.results_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
