"""Write meta/episode_outcomes.json for a LeRobot dataset from a per-episode results file.

The results file is JSON with the shape produced by the simulator evaluation:
``{"tasks": {"<env_id>": {"episodes": [{"episode": 0, "success": true}, ...]}}}``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from open_badger.data.returns import OUTCOMES_RELATIVE_PATH


def main(argv: list[str] | None = None) -> None:
    """Write ``meta/episode_outcomes.json`` from a simulator results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="LeRobot dataset root.")
    parser.add_argument(
        "--results",
        type=Path,
        help="Results JSON; defaults to <data-root>/results.json.",
    )
    parser.add_argument("--task", help="Task key in the results file when it has several.")
    args = parser.parse_args(argv)

    info = json.loads((args.data_root / "meta" / "info.json").read_text(encoding="utf-8"))
    results_path = args.results or args.data_root / "results.json"
    tasks = json.loads(results_path.read_text(encoding="utf-8"))["tasks"]
    if args.task is None:
        if len(tasks) != 1:
            parser.error(f"Results contain several tasks {sorted(tasks)}; pass --task.")
        args.task = next(iter(tasks))
    episodes = tasks[args.task]["episodes"]

    outcomes = {int(entry["episode"]): bool(entry["success"]) for entry in episodes}
    expected = set(range(int(info["total_episodes"])))
    if set(outcomes) != expected or len(outcomes) != len(episodes):
        parser.error(
            f"Results episodes do not match the dataset's {len(expected)} episodes "
            f"(0..{len(expected) - 1}), without duplicates."
        )

    output = args.data_root / OUTCOMES_RELATIVE_PATH
    output.write_text(
        json.dumps(
            {"episodes": {str(i): {"success": outcomes[i]} for i in sorted(outcomes)}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    successes = sum(outcomes.values())
    print(f"Wrote {output}: {successes}/{len(outcomes)} successful episodes.")


if __name__ == "__main__":
    main()
