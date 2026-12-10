"""Encode every clip the predictive critic reads with the frozen V-JEPA 2.1 encoder (needs a GPU).

Clips end on each episode's anchor grid and at ``anchor + horizon``; shared end frames are
encoded once. Each camera's clip is ``observation_history_steps`` frames spaced
``observation_history_spacing_seconds`` apart, with frames before the episode start repeating
its first frame. Episodes already in the cache are skipped, so an interrupted run resumes.

Usage:
    python scripts/cache_vjepa_latents.py --config configs/training/critics/latent/q_critic.yaml
    python scripts/cache_vjepa_latents.py --config ... --image-size 256 --output /tmp/c256 --episodes 0 1 2
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

from open_badger.config import load_training_config
from open_badger.data import (
    OUTCOMES_RELATIVE_PATH,
    LatentCache,
    clip_end_frames,
    effective_episode_lengths,
    load_episode_records,
    observation_history_stride,
    open_lerobot_dataset,
    selected_episode_lengths,
)
from open_badger.models.vjepa import encode_clips, load_vjepa2_1_encoder


def main() -> None:
    """Encode every clip of the job's dataset into the latent cache, skipping episodes already written."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Training YAML of the predictive critic.")
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--output", type=Path, help="Default: data.latents.cache_dir.")
    parser.add_argument("--image-size", type=int, help="Square encoder input size; default input.image_size.")
    parser.add_argument("--episodes", type=int, nargs="+", help="Only these episodes (for benchmarks).")
    parser.add_argument("--batch-size", type=int, default=8, help="Clip end frames per batch.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    model_config, data_config = load_training_config(args.config, data_config_path=args.data_config)
    input_config = model_config.get("input", {}) or {}
    image_size = (
        (args.image_size, args.image_size)
        if args.image_size
        else tuple(int(v) for v in input_config["image_size"])
    )
    sampling = data_config["sampling"]
    image_keys = list(data_config["features"]["image_keys"])
    history_steps = int(sampling["observation_history_steps"])
    horizon = int(sampling["action_horizon"])
    anchor_stride = int(data_config["latents"]["anchor_stride"])

    decode_config = copy.deepcopy(data_config)
    decode_config["sampling"]["action_horizon"] = 0
    decode_config["source"]["episodes"] = None
    dataset = open_lerobot_dataset(decode_config)
    history_stride = observation_history_stride(sampling, fps=float(dataset.meta.fps))
    records = load_episode_records(
        data_config["source"].get("outcomes_path") or Path(dataset.root) / OUTCOMES_RELATIVE_PATH
    )
    spans = selected_episode_lengths(dataset)
    lengths = effective_episode_lengths(
        spans,
        {e: bool(r["success"]) for e, r in records.items()},
        {e: r.get("first_success_frame") for e, r in records.items()},
    )

    device = torch.device(args.device)
    checkpoint = model_config["model"]["checkpoint"]
    encoder = load_vjepa2_1_encoder(checkpoint).to(device).eval().requires_grad_(False)
    tubelet, patch = int(encoder.tubelet_size), int(encoder.patch_size)
    if history_steps % tubelet or image_size[0] % patch or image_size[1] % patch:
        raise ValueError(f"History {history_steps} / image {image_size} do not tile tubelet {tubelet}, patch {patch}.")
    tokens = (history_steps // tubelet) * (image_size[0] // patch) * (image_size[1] // patch)
    root = Path(args.output or data_config["latents"]["cache_dir"])
    LatentCache.write_meta(
        root,
        {
            "encoder": {key: checkpoint.get(key) for key in ("repo_id", "revision", "weights_url")},
            "image_size": list(image_size),
            "camera_keys": image_keys,
            "history_steps": history_steps,
            "history_stride": history_stride,
            "anchor_stride": anchor_stride,
            "horizon": horizon,
            "tubelet_size": tubelet,
            "patch_size": patch,
            "tokens_per_camera": tokens,
            "embed_dim": int(encoder.embed_dim),
            "dtype": "bfloat16",
        },
    )
    cache = LatentCache(root)

    selected = sorted(args.episodes) if args.episodes else sorted(lengths)
    todo = [e for e in selected if not cache.episode_path(e).is_file()]
    plan = [(e, clip_end_frames(lengths[e], anchor_stride, horizon)) for e in todo]
    indices = [spans[e][0] + f for e, frames in plan for f in frames]
    total = len(indices)
    print(
        f"{len(selected) - len(todo)} of {len(selected)} episodes already cached; encoding {total} clips "
        f"x {len(image_keys)} cameras at {image_size} ({tokens} tokens per camera) into {root}."
    )
    if not indices:
        return
    loader = DataLoader(
        Subset(dataset, indices), batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False
    )

    pending: list[torch.Tensor] = []
    episode_iter = iter(plan)
    episode, frames = next(episode_iter)
    done = 0
    started = perf_counter()
    for batch in loader:
        per_camera = []
        for key in image_keys:
            clips = batch[key].to(device)
            if clips.ndim == 4:
                clips = clips.unsqueeze(1)
            per_camera.append(encode_clips(encoder, clips, image_size))
        latents = torch.stack(per_camera, dim=1)  # [B, cameras, tokens, embed_dim]
        if tuple(latents.shape[2:]) != (tokens, encoder.embed_dim):
            raise RuntimeError(f"Encoder returned {tuple(latents.shape)}, expected [*, *, {tokens}, {encoder.embed_dim}].")
        pending.extend(latents.to(torch.bfloat16).cpu())
        while episode is not None and len(pending) >= len(frames):
            cache.write_episode(episode, torch.stack(pending[: len(frames)]))
            pending = pending[len(frames) :]
            done += len(frames)
            rate = done / (perf_counter() - started)
            print(f"episode {episode}: {done}/{total} clips, {rate:.1f} clips/s, ~{(total - done) / rate / 60:.0f} min left")
            episode, frames = next(episode_iter, (None, None))


if __name__ == "__main__":
    main()
