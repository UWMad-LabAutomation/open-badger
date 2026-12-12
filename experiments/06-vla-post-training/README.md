# 06 VLA post-training: GR00T N1.5 with SL, RECAP and RECAP+

Three post-training runs of GR00T N1.5 on the 150-episode subset (PickPlaceCounterToCabinet, CoffeeSetupMug, OpenDrawer),
all started from the official RoboCasa365 PretrainAll checkpoint and differing only in the objective. This step runs on
SageMaker in the `open-badger:groot` image.

Config: [configs/models/groot_n1_5.yaml](../../configs/models/groot_n1_5.yaml) (every setting; only `--mode` differs between
the runs). Launch files: [configs/launch/groot_1gpu.yaml](../../configs/launch/groot_1gpu.yaml) (the three runs back to back
on one L40S, what the paper used) and [groot.yaml](../../configs/launch/groot.yaml) (three GPUs of one `ml.g6e.12xlarge`, in
parallel).

## Before you start

- The `groot` image is pushed to ECR and your account values are in the launch configs
  ([00-environment](../00-environment/README.md)).
- From [01-data](../01-data/README.md): `datasets/robocasa/pretrain_atomic/<Task>/lerobot_old` and `outputs/groot/subset.json`.
- From [05-advantage-labels](../05-advantage-labels/README.md): `outputs/advantage_labels/advantage_labels.parquet` and the
  thresholds in `labels.epsilon`.
- `WANDB_API_KEY` exported, or `wandb: {enabled: false}` in the launch file.

## 1. Stage the datasets on S3 (once)

The job reads the three task datasets from `s3.dataset_uri/<Task>/` (the prefix in
[launch/groot.yaml](../../configs/launch/groot.yaml)):

```bash
for T in PickPlaceCounterToCabinet CoffeeSetupMug OpenDrawer; do
  tools/aws/run.sh badger cloud stage-data --dataset-dir datasets/robocasa/pretrain_atomic/$T/lerobot_old \
    --s3-uri s3://<your-bucket>/open-badger/groot/datasets/$T --submit
done
```

Without `--submit` the command only prints what it would upload. The same S3 prefix is used by the simulation evaluation.

## 2. Submit

```bash
# dry run: prints the SageMaker request and what would be uploaded
tools/aws/run.sh badger cloud groot --config configs/launch/groot_1gpu.yaml --job-name groot-run-1
# launch and follow the log
tools/aws/run.sh badger cloud groot --config configs/launch/groot_1gpu.yaml --job-name groot-run-1 --submit --follow
```

The submit uploads `src/`, `configs/`, `subset.json` and the label table, and starts one `ml.g6e.2xlarge` job (cap 4 hours,
on-demand). Inside it, `badger groot train --mode sl`, `recap` and `recap_plus` run in that order. A run that hits CUDA out of
memory is retried once with half the micro-batch and twice the accumulation (same effective batch). Pass `--max-runtime-seconds`
for a short probe. A restarted job resumes each run from its last checkpoint.

**Outputs** on S3, under `s3://<your-bucket>/open-badger/jobs/groot-run-1/`:
`checkpoints/<mode>/checkpoint-500/` for `sl`, `recap` and `recap_plus` (about 20 GB each; step 250 is kept too) and
`output/` with `groot_job.json` (exit codes, seconds, whether a run retried). Step 07 reads the checkpoints from there.

### Without SageMaker

On a machine with an L40S-class GPU (48 GB): `./container.sh build --groot`, then
`./container.sh run --groot badger groot train --mode sl --wandb` (and `recap`, `recap_plus`) with the datasets, subset and
label table in place. Checkpoints go to `outputs/groot/<mode>/`. `--audit-only` prints the frozen and trainable parameters
and exits; `--max-steps 3` is a smoke run; `--micro-batch-size 8 --grad-accumulation 4` fits a smaller GPU.

## What the runs do

| | |
|---|---|
| Start | `robocasa/robocasa365_checkpoints` at revision `c484448`, `gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000` |
| Trainable | the action head (1,068.8 M parameters, flow-matching DiT, encoders, decoder, `vl_self_attention`); the Eagle backbone (1,655.4 M) is frozen. No LoRA |
| Optimization | AdamW (0.95, 0.999), lr 1e-5, weight decay 1e-5, 5% warmup, clip 1.0; micro-batch 16 x 2 accumulation; 500 updates; bf16 autocast; seed 42 |
| Data | SL: the subset's 75 successes (25 per task). RECAP and RECAP+: all 150 episodes, one sample per critic anchor |
| Identical across runs | checkpoint, trainable parameters, optimizer, schedule, effective batch, updates, seed, preprocessing |

Objectives, with `e_i` the masked flow-matching error of sample `i`, `e^c_i` the same sample with the advantage indicator in
the prompt (the two branches share noise and timestep), `M` the batch's mask total and `alpha` = 1:

    L_SL      = sum_i e_i / M
    L_RECAP   = sum_i e_i / M + alpha * sum_i e^c_i / M
    L_RECAP+  = sum_i e_i / M + alpha * sum_i w_i e^c_i / M

`w_i` is 0.25 when sample `i`'s 16-step chunk ends before its task's divergence onset, otherwise 1; with all `w = 1` RECAP+
equals RECAP. The indicator is text: the instruction becomes `<instruction>\nAdvantage: positive` (or `negative`), embedded
by the frozen backbone, so only the action head learns to read it. Human demonstrations are always positive. At inference
RECAP and RECAP+ get "Advantage: positive", the others the plain instruction. SL equals the official GR00T loss value for value
(`tests/groot/`).

Each run writes `resolved_config.json` (config, checkpoint digests, parameter report, episode and label summary), `subset.json`
and `samples.csv`; W&B logs the loss, `objective/fm_unconditional`, `fm_conditioned`, `fm_conditioned_weighted`, `mean_weight`,
`positive_fraction` and `gpu_peak_gb`.
