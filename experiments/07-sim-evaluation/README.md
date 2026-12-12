# 07 Simulation evaluation

Evaluates four policies (PretrainAll, SL, RECAP, RECAP+) in the RoboCasa simulator on 240 recorded scenes each (Table 3):
per task, the 50 scenes of the VLA subset and 30 other recorded episodes no policy trained on. This step runs on SageMaker in
the `open-badger:sim` image.

Config: [configs/evaluation/sim.yaml](../../configs/evaluation/sim.yaml). Launch files:
[sim_gate.yaml](../../configs/launch/sim_gate.yaml) and [sim.yaml](../../configs/launch/sim.yaml) (one `ml.g6e.2xlarge`, one
L40S, 4 environment workers).

Each rollout rebuilds a recorded scene from the dataset (`extras/episode_*/model.xml.gz`, metadata and first simulator state),
then loops: the policy returns a 16-step action chunk (4 denoising steps), the environment executes it open loop, until the
task's horizon (750, 600 and 750 steps) or the first success. Success is RoboCasa's `_check_success` at any step. Every policy
runs the same scenes in the same order, so policies can be compared scene by scene.

## Before you start

- Policy checkpoints from [06-vla-post-training](../06-vla-post-training/README.md) on S3, the `sim` image pushed, and the
  task datasets staged ([06, step 1](../06-vla-post-training/README.md)).
- `$BADGER` ([00-environment](../00-environment/README.md)).

## 1. Scene manifest (CPU)

```bash
$BADGER sim scenes --config configs/evaluation/sim.yaml
```

Writes `outputs/sim/scenes.json`: the subset's 150 episodes (`split: train`) and 30 other recorded episodes per task
(`split: heldout`, seed 0). It is uploaded with the job.

## 2. Point the config at your checkpoints

In [configs/evaluation/sim.yaml](../../configs/evaluation/sim.yaml), set the `checkpoint` of `sl`, `recap` and `recap_plus` to
the S3 prefixes of step 06:

```yaml
policies:
  sl:
    checkpoint: s3://<your-bucket>/open-badger/jobs/groot-run-1/checkpoints/sl/checkpoint-500/
```

`pretrain_all` has `checkpoint: null`: the job downloads the PretrainAll checkpoint itself. `indicator: positive` adds
"Advantage: positive" to the prompt of RECAP and RECAP+.

## 3. Replay gate

The data was recorded with RoboCasa 0.5.1, which was never released; the image pins 1.0.0. The gate checks that this
simulator reproduces the recordings before any policy is judged in it. No policy is involved.

```bash
tools/aws/run.sh badger cloud sim --config configs/launch/sim_gate.yaml --job-name sim-gate-1 --submit --follow
```

For 2 human demonstrations and 2 rollouts per task it rebuilds the scene, compares the first state, replays the recorded actions
and measures the state drift, compares rendered frames with the recorded video (PSNR) and the success check with the recorded
outcome. The result is `gate.json` under `s3://<your-bucket>/open-badger/jobs/sim-gate-1/checkpoints/sim/gate/`.

## 4. Evaluate the policies

```bash
tools/aws/run.sh badger cloud sim --config configs/launch/sim.yaml --job-name sim-eval-1 --submit --follow
```

The job evaluates the four policies one after another (cap 12 hours) and writes one `results-<shard>.jsonl` line per episode.
Episodes already written are skipped, so a restarted job resumes. Five videos per task and policy are saved.

## 5. Report (Table 3)

```bash
aws s3 sync s3://<your-bucket>/open-badger/jobs/sim-eval-1/checkpoints/sim outputs/sim/eval-1
$BADGER sim report --results-dir outputs/sim/eval-1 --baseline pretrain_all
```

`report.md` and `report.json` list, per policy, split and task, the success rate with a Wilson 95% interval and the mean
steps to success; the macro average over the three tasks with a stratified bootstrap interval; and the comparison with the
baseline on shared scenes (scenes only one of the two solved, McNemar p, paired bootstrap of the difference).

### Without SageMaker

On a machine with an NVIDIA GPU: `./container.sh build --sim`, then `./container.sh run --sim badger sim gate`, and
`badger sim eval --config configs/evaluation/sim.yaml --policy sl --checkpoint <local checkpoint dir>` for each policy
(`--shard i --shards n` splits a policy over several processes).
