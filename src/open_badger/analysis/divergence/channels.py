"""Outcome-separation statistics of per-channel pairwise distances.

A *channel* is anything with a pairwise distance between the episodes of one task at one timestep:
one of the 1,536 V-JEPA tokens, a robot state dimension, or a combined visual+state distance. For
channel ``k`` the distances form ``D[k, i, j]`` and every statistic here follows from bilinear forms
``w_a^T D[k] w_b`` of that matrix with episode weight vectors, so the same kernel serves the
observed labels (0/1 weights), episode bootstrap resamples (multiplicity weights), label
permutations, split halves and matched subsamples without ever building pairwise difference tensors.

All aggregates are float64. Pair means exclude an episode's pairing with itself, and pairs are never
treated as independent observations: uncertainty comes from episode resampling and from label
permutations of whole episodes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

LAYOUT_MODES = ("layout", "layout_style")


def seed_for(*parts: Any) -> int:
    """Deterministic 63-bit seed from any sequence of parts."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63)


@dataclass(frozen=True)
class AnalysisOptions:
    """Bootstrap, permutation, kNN, split-half and scene settings of the divergence statistics."""
    bootstrap: int = 200
    permutations: int = 1000
    knn_permutations: int = 200
    knn_ks: tuple[int, ...] = (1, 10)
    headline_knn: int = 10
    halves: int = 4
    matched: int = 20
    scene_key: str | None = "layout"
    min_scene_pairs: int = 20
    quantiles: tuple[float, ...] = (0.005, 0.025, 0.975, 0.995)
    ci_level: float = 0.95
    min_per_class: int = 6
    token_chunk: int = 128
    replicate_chunk: int = 250
    seed: int = 0

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> AnalysisOptions:
        """Settings from the ``statistics`` block of the analysis config."""
        stats = config.get("statistics", {}) or {}
        built = cls(
            bootstrap=int(stats.get("bootstrap", cls.bootstrap)),
            permutations=int(stats.get("permutations", cls.permutations)),
            knn_permutations=int(stats.get("knn_permutations", cls.knn_permutations)),
            knn_ks=tuple(int(k) for k in stats.get("knn_ks", cls.knn_ks)),
            headline_knn=int(stats.get("headline_knn", cls.headline_knn)),
            halves=int(stats.get("halves", cls.halves)),
            matched=int(stats.get("matched", cls.matched)),
            scene_key=stats.get("scene_key", cls.scene_key),
            min_scene_pairs=int(stats.get("min_scene_pairs", cls.min_scene_pairs)),
            quantiles=tuple(float(q) for q in stats.get("quantiles", cls.quantiles)),
            ci_level=float(stats.get("ci_level", cls.ci_level)),
            min_per_class=int(stats.get("min_per_class", cls.min_per_class)),
            token_chunk=int(stats.get("token_chunk", cls.token_chunk)),
            replicate_chunk=int(stats.get("replicate_chunk", cls.replicate_chunk)),
            seed=int(stats.get("seed", cls.seed)),
        )
        if built.headline_knn not in built.knn_ks:
            raise ValueError("statistics.headline_knn must be one of statistics.knn_ks.")
        if built.scene_key not in (None, *LAYOUT_MODES):
            raise ValueError(f"statistics.scene_key must be null or one of {LAYOUT_MODES}.")
        if built.min_per_class < 4:
            raise ValueError("statistics.min_per_class must be at least 4 (halves need two per class).")
        return built


# ---- AUROC ------------------------------------------------------------------------------------


def auroc_scores(score: torch.Tensor, fail_query: torch.Tensor, success_query: torch.Tensor) -> torch.Tensor:
    """Tie-aware AUROC of ``score`` for failure vs success queries: ``[R, K, N]`` -> ``[R, K]``.

    ``fail_query`` and ``success_query`` are ``[R, K, N]`` or broadcastable booleans; non-finite
    scores are dropped. NaN where a class has no queries.
    """
    valid = torch.isfinite(score)
    fail = fail_query & valid
    succ = success_query & valid
    inf = torch.full_like(score, float("inf"))
    ordered = torch.where(succ, score, inf).sort(dim=-1).values
    probe = torch.where(fail, score, torch.zeros_like(score)).contiguous()
    below = torch.searchsorted(ordered, probe, right=False).to(score.dtype)
    at_most = torch.searchsorted(ordered, probe, right=True).to(score.dtype)
    wins = ((below + 0.5 * (at_most - below)) * fail).sum(-1)
    pairs = fail.sum(-1).to(score.dtype) * succ.sum(-1).to(score.dtype)
    return torch.where(pairs > 0, wins / pairs.clamp_min(1), torch.full_like(wins, float("nan")))


# ---- label batches ---------------------------------------------------------------------------


@dataclass
class LabelSet:
    """Reference weights per replicate: ``ws``/``wf`` are ``[R, N]`` success/failure weights."""

    ws: torch.Tensor
    wf: torch.Tensor
    binary: bool


def _binary(success_masks: torch.Tensor, failure_masks: torch.Tensor) -> LabelSet:
    return LabelSet(success_masks.double(), failure_masks.double(), True)


def permutation_keys(seed: int, permutations: int, episodes: int) -> torch.Tensor:
    """Uniform keys ``[permutations, episodes]`` whose ranks define the outcome-label permutations."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((permutations, episodes), generator=generator, dtype=torch.float64)


def permuted_success(
    keys: torch.Tensor, success: np.ndarray, blocks: np.ndarray | None = None
) -> torch.Tensor:
    """``[P, N]`` success labelings with the observed count of successes (per block if given).

    Episodes keep their random key from ``keys`` across timesteps, so a permutation is one labeling
    of the episodes that stays coherent as the active set shrinks.
    """
    out = torch.zeros(keys.shape, dtype=torch.bool)
    groups = [np.arange(keys.shape[1])] if blocks is None else [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    for members in groups:
        count = int(success[members].sum())
        if count == 0 or len(members) == 0:
            continue
        idx = torch.as_tensor(members)
        ranks = keys[:, idx].argsort(dim=1, descending=True).argsort(dim=1)
        out[:, idx] = ranks < count
    return out


def bootstrap_weights(success: np.ndarray, replicates: int, seed: int) -> LabelSet:
    """Episode multiplicities of ``replicates`` resamples drawn within each outcome class."""
    generator = torch.Generator().manual_seed(seed)
    n = len(success)
    ws = torch.zeros(replicates, n, dtype=torch.float64)
    wf = torch.zeros(replicates, n, dtype=torch.float64)
    for target, members in ((ws, np.flatnonzero(success)), (wf, np.flatnonzero(~success))):
        draws = torch.randint(len(members), (replicates, len(members)), generator=generator)
        counts = torch.zeros(replicates, len(members), dtype=torch.float64)
        counts.scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float64))
        target[:, torch.as_tensor(members)] = counts
    return LabelSet(ws, wf, False)


def task_half_assignment(success: np.ndarray, halves: int, seed: int) -> np.ndarray:
    """``[halves, N]`` membership of half A for random outcome-stratified splits of a task's episodes.

    The assignment is made once per task, so an episode keeps its half at every timestep and a
    selection made on half A never sees half B's episodes.
    """
    generator = torch.Generator().manual_seed(seed)
    success = np.asarray(success, dtype=bool)
    in_a = np.zeros((halves, len(success)), dtype=bool)
    for r in range(halves):
        for members in (np.flatnonzero(success), np.flatnonzero(~success)):
            order = torch.randperm(len(members), generator=generator).numpy()
            in_a[r, members[order[: len(members) // 2]]] = True
    return in_a


def half_label_sets(success: np.ndarray, in_a: np.ndarray) -> LabelSet:
    """``2 * R`` binary sets: for each split, the episodes of half A then those of half B."""
    s_mask, f_mask = torch.as_tensor(success), torch.as_tensor(~success)
    ws, wf = [], []
    for row in torch.as_tensor(in_a):
        for half in (row, ~row):
            ws.append(s_mask & half)
            wf.append(f_mask & half)
    return _binary(torch.stack(ws), torch.stack(wf))


def matched_label_sets(success: np.ndarray, repeats: int, seed: int) -> LabelSet:
    """Subsamples with equally many successes and failures (the smaller class's size)."""
    generator = torch.Generator().manual_seed(seed)
    s_idx, f_idx = np.flatnonzero(success), np.flatnonzero(~success)
    size = min(len(s_idx), len(f_idx))
    n = len(success)
    ws = torch.zeros(repeats, n, dtype=torch.bool)
    wf = torch.zeros(repeats, n, dtype=torch.bool)
    for r in range(repeats):
        for target, members in ((ws, s_idx), (wf, f_idx)):
            pick = torch.randperm(len(members), generator=generator)[:size].numpy()
            target[r, torch.as_tensor(members[pick])] = True
    return _binary(ws, wf)


def scene_pair_mask(groups: np.ndarray | None, n: int) -> torch.Tensor:
    """Boolean ``[N, N]`` of pairs from the same scene group (all distinct pairs if ``groups`` is None)."""
    if groups is None:
        mask = torch.ones(n, n, dtype=torch.bool)
    else:
        codes = torch.as_tensor(np.unique(groups, return_inverse=True)[1])
        mask = codes[:, None] == codes[None, :]
    mask.fill_diagonal_(False)
    return mask


# ---- bilinear kernel --------------------------------------------------------------------------


def group_statistics(
    d: torch.Tensor,
    labels: LabelSet,
    pairs: torch.Tensor,
    *,
    want_auroc: bool,
    chunk: int,
    squared: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Class pair means and (for binary labels) leave-one-out AUROC for each replicate.

    ``d`` is ``[Tc, N, N]`` float64 with zero diagonal and ``pairs`` the boolean ``[N, N]`` of pairs
    that may contribute (``d`` is multiplied by it). Returns ``[R, Tc]`` tensors ``mean_ss``,
    ``mean_ff``, ``mean_sf`` and, if requested, ``auroc`` (score: mean distance to successes minus
    mean distance to failures, so large means failure-like). ``squared`` (``d`` squared) adds
    ``msq_*`` second moments.
    """
    tc, n, _ = d.shape
    g = pairs.to(d.device, d.dtype)
    flat = (d * g).reshape(tc * n, n)
    flat_sq = None if squared is None else (squared * g).reshape(tc * n, n)
    results: dict[str, list[torch.Tensor]] = {}

    def add(name: str, value: torch.Tensor) -> None:
        results.setdefault(name, []).append(value)

    for r0 in range(0, labels.ws.shape[0], chunk):
        s = labels.ws[r0 : r0 + chunk].to(d.device, d.dtype)
        f = labels.wf[r0 : r0 + chunk].to(d.device, d.dtype)
        r = s.shape[0]
        gs, gf = s @ g, f @ g  # [r, N]: weight of same-scene references of each episode, excluding itself
        pairs_ss, pairs_ff, pairs_sf = 0.5 * (s * gs).sum(1), 0.5 * (f * gf).sum(1), (s * gf).sum(1)
        ds = (flat @ s.T).reshape(tc, n, r)
        df = (flat @ f.T).reshape(tc, n, r)
        sums = {
            "ss": 0.5 * (ds * s.T[None]).sum(1),
            "ff": 0.5 * (df * f.T[None]).sum(1),
            "sf": (df * s.T[None]).sum(1),
        }
        counts = {"ss": pairs_ss, "ff": pairs_ff, "sf": pairs_sf}
        nan = torch.full_like(sums["ss"], float("nan"))
        for key, total in sums.items():
            add(f"mean_{key}", torch.where(counts[key] > 0, total / counts[key].clamp_min(1e-300), nan).T)
        if flat_sq is not None:
            qs = (flat_sq @ s.T).reshape(tc, n, r)
            qf = (flat_sq @ f.T).reshape(tc, n, r)
            sq_sums = {"ss": 0.5 * (qs * s.T[None]).sum(1), "ff": 0.5 * (qf * f.T[None]).sum(1), "sf": (qf * s.T[None]).sum(1)}
            for key, total in sq_sums.items():
                add(f"msq_{key}", torch.where(counts[key] > 0, total / counts[key].clamp_min(1e-300), nan).T)
        for key, count in counts.items():
            add(f"pairs_{key}", count)
        if want_auroc:
            n_s, n_f = gs.T[None], gf.T[None]  # [1, N, r]
            usable = (n_s > 0) & (n_f > 0)
            nan_score = torch.full_like(ds, float("nan"))
            score = torch.where(usable, ds / n_s.clamp_min(1e-300) - df / n_f.clamp_min(1e-300), nan_score)
            score = score.permute(2, 0, 1).contiguous()  # [r, Tc, N]
            add("auroc", auroc_scores(score, (f > 0)[:, None, :], (s > 0)[:, None, :]))
    return {name: torch.cat(parts, dim=0) for name, parts in results.items()}


def _nan_std(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    mean = torch.nanmean(x, dim=dim, keepdim=True)
    count = torch.isfinite(x).sum(dim).clamp_min(2).to(x.dtype)
    return (torch.nansum((x - mean) ** 2, dim=dim) / (count - 1)).sqrt()


def _nan_quantile(x: torch.Tensor, q: Sequence[float]) -> torch.Tensor:
    return torch.nanquantile(x, torch.tensor(list(q), dtype=x.dtype, device=x.device), dim=0)


def relative_divergence(stats: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Within-class mean (equal weight for success-success and failure-failure), absolute and relative divergence."""
    within = 0.5 * (stats["mean_ss"] + stats["mean_ff"])
    absolute = stats["mean_sf"] - within
    relative = torch.where(within > 0, absolute / within.clamp_min(1e-300), torch.full_like(within, float("nan")))
    return {"within": within, "abs_div": absolute, "rel_div": relative}


# ---- analyzer ---------------------------------------------------------------------------------


class ChannelAnalyzer:
    """Every statistic of one task at one timestep for a set of channels, computed chunk by chunk.

    ``success`` marks the active episodes' outcomes; ``keys`` are the task-wide permutation keys
    restricted to those episodes (shape ``[P, N]``); ``scenes`` optionally holds one scene id per
    episode. ``process`` consumes ``[Tc, N, N]`` float32 distance chunks and fills ``outputs``.
    """

    def __init__(
        self,
        success: np.ndarray,
        keys: torch.Tensor,
        options: AnalysisOptions,
        device: torch.device,
        *,
        scenes: np.ndarray | None = None,
        halves: np.ndarray | None = None,
        seed: int = 0,
        channels: int,
        knn: bool = True,
    ) -> None:
        self.options = options
        self.device = device
        self.success = np.asarray(success, dtype=bool)
        self.n = len(self.success)
        self.channels = channels
        self.knn = knn
        n_s = int(self.success.sum())
        if min(n_s, self.n - n_s) < options.min_per_class:
            raise ValueError("Too few episodes of one outcome for the configured statistics.")
        s_mask = torch.as_tensor(self.success)
        self.observed = _binary(s_mask[None], (~s_mask)[None])
        self.bootstrap = bootstrap_weights(self.success, options.bootstrap, seed_for(seed, "boot")) if options.bootstrap else None
        perm = permuted_success(keys[: options.permutations], self.success)
        self.permuted = _binary(perm, ~perm) if options.permutations else None
        self.halves = half_label_sets(self.success, halves) if halves is not None and len(halves) else None
        self.matched = matched_label_sets(self.success, options.matched, seed_for(seed, "matched")) if options.matched else None
        self.all_pairs = scene_pair_mask(None, self.n)
        self.scene_pairs = None
        self.scene_counts: dict[str, int] = {}
        self.layout_permuted = None
        if scenes is not None and options.scene_key:
            self.scene_pairs = scene_pair_mask(scenes, self.n)
            ss = int((self.scene_pairs & torch.as_tensor(np.outer(self.success, self.success))).sum()) // 2
            ff = int((self.scene_pairs & torch.as_tensor(np.outer(~self.success, ~self.success))).sum()) // 2
            sf = int((self.scene_pairs & torch.as_tensor(np.outer(self.success, ~self.success))).sum())
            self.scene_counts = {"scene_pairs_ss": ss, "scene_pairs_ff": ff, "scene_pairs_sf": sf}
            if min(ss, ff, sf) < options.min_scene_pairs:
                self.scene_pairs = None
            elif options.permutations:
                blocked = permuted_success(keys[: options.permutations], self.success, np.asarray(scenes))
                self.layout_permuted = _binary(blocked, ~blocked)
        self.outputs: dict[str, np.ndarray] = {}
        self._maxima: dict[str, torch.Tensor] = {}
        self._valid: torch.Tensor | None = None

    # -- bookkeeping --

    def _put(self, name: str, value: torch.Tensor, sl: slice) -> None:
        array = value.detach().cpu().numpy().astype(np.float64)
        if name not in self.outputs:
            self.outputs[name] = np.full(array.shape[:-1] + (self.channels,), np.nan)
        self.outputs[name][..., sl] = array

    def _max(self, name: str, value: torch.Tensor) -> None:
        self._maxima[name] = value if name not in self._maxima else torch.maximum(self._maxima[name], value)

    def finish(self) -> dict[str, np.ndarray]:
        """Every accumulated statistic as float64 arrays, including the permutation maxima."""
        for name, value in self._maxima.items():
            self.outputs[name] = value.detach().cpu().numpy().astype(np.float64)
        return self.outputs

    # -- statistics --

    def _null_summary(
        self, name: str, observed: torch.Tensor, null: torch.Tensor, sl: slice, center: float = 0.0
    ) -> None:
        mean = torch.nanmean(null, dim=0)
        std = _nan_std(null, 0)
        self._put(f"{name}_null_mean", mean, sl)
        self._put(f"{name}_null_std", std, sl)
        self._put(f"{name}_null_quantiles", _nan_quantile(null, self.options.quantiles), sl)
        exceed = ((null - center).abs() >= (observed - center).abs()[None]).sum(0).to(observed.dtype)
        self._put(f"{name}_p_perm", (1.0 + exceed) / (1.0 + torch.isfinite(null).sum(0)), sl)
        z = (observed - mean) / std.clamp_min(1e-300)
        self._put(f"{name}_z", z, sl)
        null_z = ((null - mean) / std.clamp_min(1e-300)).abs()
        if self._valid is not None:
            null_z = torch.where(self._valid[None, :], null_z, torch.zeros_like(null_z))
        self._max(f"{name}_max_abs_z_perm", torch.nan_to_num(null_z, nan=0.0).amax(dim=1))

    def process(self, distances: torch.Tensor, sl: slice, valid: np.ndarray | None = None) -> None:
        """Fill the statistics of the channels in ``sl``; ``valid`` marks channels allowed into the max-T maxima."""
        self._valid = None if valid is None else torch.as_tensor(valid, device=self.device)
        opts, chunk = self.options, self.options.replicate_chunk
        d32 = distances.to(self.device)
        d = d32.double()
        d.diagonal(dim1=1, dim2=2).zero_()
        squared = d * d

        obs = group_statistics(d, self.observed, self.all_pairs, want_auroc=True, chunk=chunk, squared=squared)
        for key in ("ss", "ff", "sf"):
            self._put(f"mean_{key}", obs[f"mean_{key}"][0], sl)
            variance = (obs[f"msq_{key}"] - obs[f"mean_{key}"] ** 2).clamp_min(0)
            self._put(f"pair_std_{key}", variance[0].sqrt(), sl)
        div = relative_divergence(obs)
        for key, value in div.items():
            self._put(key, value[0], sl)
        self._put("auroc", obs["auroc"][0], sl)
        total_pairs = obs["pairs_ss"][0] + obs["pairs_ff"][0] + obs["pairs_sf"][0]
        self._put(
            "mean_all",
            (obs["mean_ss"][0] * obs["pairs_ss"][0] + obs["mean_ff"][0] * obs["pairs_ff"][0] + obs["mean_sf"][0] * obs["pairs_sf"][0]) / total_pairs,
            sl,
        )
        del squared

        if self.bootstrap is not None:
            boot = group_statistics(d, self.bootstrap, self.all_pairs, want_auroc=False, chunk=chunk)
            bdiv = relative_divergence(boot)
            lo, hi = (1 - opts.ci_level) / 2, 1 - (1 - opts.ci_level) / 2
            for key in ("rel_div", "abs_div", "mean_ss", "mean_ff", "mean_sf"):
                values = bdiv[key] if key in bdiv else boot[key]
                self._put(f"{key}_boot_se", _nan_std(values, 0), sl)
                if key in ("rel_div", "abs_div"):
                    self._put(f"{key}_ci_lo", _nan_quantile(values, [lo])[0], sl)
                    self._put(f"{key}_ci_hi", _nan_quantile(values, [hi])[0], sl)
        if self.permuted is not None:
            perm = group_statistics(d, self.permuted, self.all_pairs, want_auroc=True, chunk=chunk)
            self._null_summary("rel_div", div["rel_div"][0], relative_divergence(perm)["rel_div"], sl)
            self._null_summary("auroc", obs["auroc"][0], perm["auroc"], sl, 0.5)
        if self.halves is not None:
            half = group_statistics(d, self.halves, self.all_pairs, want_auroc=True, chunk=chunk)
            self._put("half_rel_div", relative_divergence(half)["rel_div"], sl)
            self._put("half_auroc", half["auroc"], sl)
        if self.matched is not None:
            matched = group_statistics(d, self.matched, self.all_pairs, want_auroc=True, chunk=chunk)
            mrel = relative_divergence(matched)["rel_div"]
            self._put("matched_rel_div_mean", torch.nanmean(mrel, 0), sl)
            self._put("matched_rel_div_std", _nan_std(mrel, 0), sl)
            self._put("matched_auroc_mean", torch.nanmean(matched["auroc"], 0), sl)
            self._put("matched_auroc_std", _nan_std(matched["auroc"], 0), sl)
        if self.scene_pairs is not None:
            same = group_statistics(d, self.observed, self.scene_pairs, want_auroc=False, chunk=chunk)
            sdiv = relative_divergence(same)
            self._put("scene_rel_div", sdiv["rel_div"][0], sl)
            self._put("scene_abs_div", sdiv["abs_div"][0], sl)
            if self.layout_permuted is not None:
                sperm = group_statistics(d, self.layout_permuted, self.scene_pairs, want_auroc=False, chunk=chunk)
                null = relative_divergence(sperm)["rel_div"]
                mean, std = torch.nanmean(null, 0), _nan_std(null, 0)
                self._put("scene_rel_div_null_mean", mean, sl)
                self._put("scene_rel_div_null_std", std, sl)
                self._put("scene_rel_div_z", (sdiv["rel_div"][0] - mean) / std.clamp_min(1e-300), sl)
                exceed = (null.abs() >= sdiv["rel_div"][0].abs()[None]).sum(0).to(mean.dtype)
                self._put("scene_rel_div_p_perm", (1.0 + exceed) / (1.0 + torch.isfinite(null).sum(0)), sl)
        if self.knn:
            self._neighbors(d32, sl)

    def _neighbors(self, d32: torch.Tensor, sl: slice) -> None:
        opts = self.options
        kmax = min(max(opts.knn_ks), self.n - 1)
        masked = d32.clone()
        masked.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        nearest = masked.topk(kmax, dim=-1, largest=False).indices  # [Tc, N, kmax]
        failure = torch.as_tensor(~self.success, device=nearest.device)
        queries_f = failure[None, None, :]
        queries_s = (~failure)[None, None, :]
        for k in opts.knn_ks:
            k = min(k, kmax)
            fraction = failure[nearest[..., :k]].double().mean(-1)  # [Tc, N]
            self._put(f"knn_auroc_k{k}", auroc_scores(fraction[None], queries_f, queries_s)[0], sl)
            self._put(f"nn_fail_given_fail_k{k}", (fraction * failure).sum(-1) / failure.sum(), sl)
            self._put(f"nn_fail_given_success_k{k}", (fraction * ~failure).sum(-1) / (~failure).sum(), sl)
        if self.permuted is not None and opts.knn_permutations:
            k = min(opts.headline_knn, kmax)
            observed = self.outputs[f"knn_auroc_k{k}"][sl]
            labelings = self.permuted.wf[: opts.knn_permutations].bool().to(nearest.device)
            parts = []
            for p0 in range(0, labelings.shape[0], 50):
                block = labelings[p0 : p0 + 50]
                fraction = block[:, nearest[..., :k]].double().mean(-1)  # [p, Tc, N]
                parts.append(auroc_scores(fraction, block[:, None, :], (~block)[:, None, :]))
            null = torch.cat(parts, 0)
            self._null_summary(f"knn_auroc_k{k}", torch.as_tensor(observed, device=null.device), null, sl, 0.5)
