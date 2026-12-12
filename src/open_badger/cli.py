"""The ``badger`` command (also ``python -m open_badger``): one entry point for every workflow.

    badger <command> [options]            badger <group> <command> [options]
    badger train --config configs/training/critics/latent/state_value.yaml
    badger evaluate value --config ... --checkpoint ... --split valid
    badger analyze divergence --stage plots report

``badger <command> --help`` shows the options of one command.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS: dict[str, tuple[str, str]] = {
    "train": ("open_badger.training.run", "Train a model from a job config, or run a VLA smoke test."),
    "audit": ("open_badger.training.audit", "Print trainable parameters, precision, optimizer groups and inputs."),
    "sweep": ("open_badger.training.sweep_runner", "Run the experiments of a sweep config one after another."),
    "cloud": ("open_badger.launch.jobs", "Stage data, submit and follow SageMaker training jobs."),
    "prepare-dataset": ("open_badger.data.preparation", "Open a LeRobot dataset and ensure quantile statistics."),
    "prepare-outcomes": ("open_badger.data.outcomes", "Write meta/episode_outcomes.json from a results file."),
    "convert-robocasa": ("open_badger.data.robocasa", "Convert and merge RoboCasa tasks into one LeRobot dataset."),
    "critic-split": ("open_badger.data.critic_split", "Write the fixed test split and train-only statistics."),
    "encode-latents": ("open_badger.data.encode_latents", "Cache V-JEPA 2.1 latents of every critic clip (GPU)."),
    "groot subset": ("open_badger.groot.subset", "Choose the fixed episode subset of the GR00T experiments."),
    "groot thresholds": ("open_badger.groot.labels", "Advantage distributions and per-task threshold candidates of the subset."),
    "groot train": ("open_badger.groot.train", "GR00T N1.5 post-training: SL, RECAP or RECAP+ (GR00T image)."),
    "sim scenes": ("open_badger.sim.scenes", "Choose the recorded scenes of the simulation evaluation."),
    "sim gate": ("open_badger.sim.gate", "Replay recorded episodes in the simulator and compare with the recording (sim image)."),
    "sim eval": ("open_badger.sim.rollout", "Roll out one policy on the recorded scenes (sim image)."),
    "sim report": ("open_badger.sim.stats", "Success rates with intervals and paired comparisons of the rollouts."),
    "evaluate value": ("open_badger.evaluation.value", "Unweighted value critic evaluation by task, phase and split."),
    "evaluate factorized": ("open_badger.evaluation.factorized", "Factorized critic evaluation and penalty sweep."),
    "evaluate sensitivity": ("open_badger.evaluation.sensitivity", "How critic outputs change when only actions change."),
    "analyze distances": ("open_badger.analysis.distances.run", "Pairwise latent distances of successes and failures."),
    "analyze divergence": ("open_badger.analysis.divergence.run", "Token, state and joint outcome divergence."),
    "analyze advantages": ("open_badger.analysis.advantages.run", "Offline n-step advantage labels."),
}


def usage() -> str:
    """Help text listing every command."""
    width = max(len(name) for name in COMMANDS)
    lines = [f"  {name:<{width}}  {summary}" for name, (_, summary) in COMMANDS.items()]
    return "usage: badger <command> [options]\n\ncommands:\n" + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``argv`` to the command's ``main``; returns its exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage(), end="")
        return 0
    words = 2 if len(argv) > 1 and f"{argv[0]} {argv[1]}" in COMMANDS else 1
    name = " ".join(argv[:words])
    if name not in COMMANDS:
        print(f"badger: unknown command {name!r}\n\n{usage()}", end="", file=sys.stderr)
        return 2
    module = importlib.import_module(COMMANDS[name][0])
    sys.argv = [f"badger {name}", *argv[words:]]
    result = module.main(argv[words:])
    return int(result or 0)
