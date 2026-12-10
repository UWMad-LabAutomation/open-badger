"""Paired modality comparisons and action divergence conditional on visual/state neighbourhoods.

Everything here is a function of pairwise distance matrices and outcome labels. Uncertainty comes
from resampling or permuting whole episodes: resamples are multiplicity weights over episodes
(bootstrap within each outcome) and permutations relabel episodes with the task's shared keys.
Neighbour lists use distances only; the same/opposite-outcome classification and every statistic
derived from it are recomputed for each resample and permutation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from open_badger.analysis.channels import (
    LabelSet,
    auroc_scores,
    bootstrap_weights,
    group_statistics,
    permuted_success,
    relative_divergence,
    scene_pair_mask,
)

# ---- weights ----------------------------------------------------------------------------------


def weight_grid(step: float = 0.25) -> list[tuple[float, float, float]]:
    """Visual/state/action weights on the simplex with spacing ``step`` plus the equal-weight point."""
    n = round(1.0 / step)
    points = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
    points.append((1 / 3, 1 / 3, 1 / 3))
    return points


def weight_name(w: Sequence[float]) -> str:
    return f"v{w[0]:.3f}_s{w[1]:.3f}_a{w[2]:.3f}"


def mean_pair_distance(d: np.ndarray) -> float:
    n = d.shape[0]
    return float(d[~np.eye(n, dtype=bool)].mean())


def combine(matrices: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """``sum_m w_m D_m / mean(D_m)`` in float64 (each distance divided by its mean pairwise distance)."""
    out = np.zeros(matrices[0].shape, dtype=np.float64)
    for matrix, w in zip(matrices, weights, strict=True):
        if w:
            out += w * matrix.astype(np.float64) / mean_pair_distance(matrix)
    return out


# ---- weighted AUROC and paired deltas -----------------------------------------------------------


def weighted_auroc(score: torch.Tensor, w_fail: torch.Tensor, w_success: torch.Tensor) -> torch.Tensor:
    """Tie-aware AUROC of failure-likeness ``score`` ``[R, K, N]`` with episode multiplicities as weights."""
    valid = torch.isfinite(score)
    wf = torch.where(valid, w_fail.expand_as(score), torch.zeros_like(score))
    ws = torch.where(valid, w_success.expand_as(score), torch.zeros_like(score))
    inf = torch.full_like(score, float("inf"))
    ordered, order = torch.where(ws > 0, score, inf).sort(dim=-1)
    cumulative = torch.cat([torch.zeros_like(score[..., :1]), ws.gather(-1, order).cumsum(-1)], dim=-1)
    probe = torch.where(wf > 0, score, torch.zeros_like(score)).contiguous()
    below = cumulative.gather(-1, torch.searchsorted(ordered, probe, right=False))
    at_most = cumulative.gather(-1, torch.searchsorted(ordered, probe, right=True))
    wins = ((below + 0.5 * (at_most - below)) * wf).sum(-1)
    pairs = wf.sum(-1) * ws.sum(-1)
    return torch.where(pairs > 0, wins / pairs.clamp_min(1e-300), torch.full_like(wins, float("nan")))


def weighted_loo_auroc(d: torch.Tensor, labels: LabelSet, pairs: torch.Tensor, chunk: int = 250) -> torch.Tensor:
    """Leave-one-episode-out distance-discriminant AUROC under episode weights: ``[K, N, N]`` -> ``[R, K]``."""
    k, n, _ = d.shape
    g = pairs.to(d.device, d.dtype)
    flat = (d * g).reshape(k * n, n)
    parts = []
    for r0 in range(0, labels.ws.shape[0], chunk):
        s = labels.ws[r0 : r0 + chunk].to(d.device, d.dtype)
        f = labels.wf[r0 : r0 + chunk].to(d.device, d.dtype)
        r = s.shape[0]
        to_s = (flat @ s.T).reshape(k, n, r)
        to_f = (flat @ f.T).reshape(k, n, r)
        gs, gf = (s @ g).T[None], (f @ g).T[None]
        usable = (gs > 0) & (gf > 0)
        score = torch.where(usable, to_s / gs.clamp_min(1e-300) - to_f / gf.clamp_min(1e-300), torch.full_like(to_s, float("nan")))
        parts.append(weighted_auroc(score.permute(2, 0, 1).contiguous(), f[:, None, :], s[:, None, :]))
    return torch.cat(parts, dim=0)


def _rel_div(d: torch.Tensor, labels: LabelSet, pairs: torch.Tensor, chunk: int) -> torch.Tensor:
    return relative_divergence(group_statistics(d, labels, pairs, want_auroc=False, chunk=chunk))["rel_div"]


def paired_deltas(
    d: torch.Tensor, success: np.ndarray, keys: torch.Tensor, baseline: int, *, bootstrap: int, permutations: int,
    ci_level: float, seed: int, chunk: int = 250,
) -> dict[str, np.ndarray]:
    """Differences of AUROC and relative divergence of every channel against channel ``baseline``.

    Bootstrap: the same episode resamples for all channels (paired), CI and a two-sided p-value from
    the resampled differences. Permutation: the outcome labels are shuffled (shared keys) and both
    statistics recomputed, giving the difference expected when neither channel knows the outcome.
    """
    d = d.double()
    d.diagonal(dim1=1, dim2=2).zero_()
    k, n, _ = d.shape
    pairs = scene_pair_mask(None, n)
    s = torch.as_tensor(success)
    observed = LabelSet(s[None].double(), (~s)[None].double(), True)
    out: dict[str, np.ndarray] = {}

    def put(name: str, value: torch.Tensor) -> None:
        out[name] = value.detach().cpu().numpy().astype(np.float64)

    auroc = weighted_loo_auroc(d, observed, pairs)[0]
    rel = _rel_div(d, observed, pairs, chunk)[0]
    put("delta_auroc", auroc - auroc[baseline])
    put("delta_rel_div", rel - rel[baseline])
    lo, hi = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    q = torch.tensor([lo, hi], dtype=torch.float64)
    if bootstrap:
        boot = bootstrap_weights(success, bootstrap, seed)
        for name, values in (("auroc", weighted_loo_auroc(d, boot, pairs, chunk)), ("rel_div", _rel_div(d, boot, pairs, chunk))):
            delta = values - values[:, baseline : baseline + 1]
            put(f"delta_{name}_boot_se", delta.std(0, unbiased=True))
            put(f"delta_{name}_ci_lo", torch.nanquantile(delta, q[0], dim=0))
            put(f"delta_{name}_ci_hi", torch.nanquantile(delta, q[1], dim=0))
            below, above = (delta <= 0).sum(0), (delta >= 0).sum(0)
            put(f"delta_{name}_boot_p", torch.clamp(2.0 * (1.0 + torch.minimum(below, above)) / (1.0 + bootstrap), max=1.0))
    if permutations:
        perm = permuted_success(keys[:permutations], success)
        labels = LabelSet(perm.double(), (~perm).double(), True)
        stats = group_statistics(d, labels, pairs, want_auroc=True, chunk=chunk)
        null_rel = relative_divergence(stats)["rel_div"]
        for name, observed_delta, values in (("auroc", auroc - auroc[baseline], stats["auroc"]), ("rel_div", rel - rel[baseline], null_rel)):
            null = values - values[:, baseline : baseline + 1]
            put(f"delta_{name}_null_mean", torch.nanmean(null, 0))
            put(f"delta_{name}_null_std", torch.sqrt(torch.nanmean((null - torch.nanmean(null, 0)) ** 2, 0)))
            exceed = ((null - torch.nanmean(null, 0)).abs() >= (observed_delta - torch.nanmean(null, 0)).abs()[None]).sum(0)
            put(f"delta_{name}_p_perm", (1.0 + exceed) / (1.0 + torch.isfinite(null).sum(0)))
    return out


def null_distributions(d: torch.Tensor, success: np.ndarray, keys: torch.Tensor, permutations: int, chunk: int = 250) -> dict[str, np.ndarray]:
    """``[P, K]`` relative divergence and AUROC of every channel under the shared outcome permutations."""
    d = d.double()
    d.diagonal(dim1=1, dim2=2).zero_()
    perm = permuted_success(keys[:permutations], success)
    labels = LabelSet(perm.double(), (~perm).double(), True)
    stats = group_statistics(d, labels, scene_pair_mask(None, d.shape[1]), want_auroc=True, chunk=chunk)
    return {"rel_div_null": relative_divergence(stats)["rel_div"].cpu().numpy(), "auroc_null": stats["auroc"].cpu().numpy()}


# ---- conditional action divergence --------------------------------------------------------------


def nearest_neighbors(base: np.ndarray, k: int, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Directed pairs ``(query, neighbour)`` of every episode's ``k`` nearest others under ``base`` (label-free)."""
    d = np.array(base, dtype=np.float64)
    np.fill_diagonal(d, np.inf)
    if allowed is not None:
        d[~allowed] = np.inf
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    query = np.repeat(np.arange(len(d)), order.shape[1])
    neighbor = order.reshape(-1)
    keep = np.isfinite(d[query, neighbor])
    return query[keep], neighbor[keep]


def standardized_gap(
    action: torch.Tensor, base: torch.Tensor, bins: torch.Tensor, same: torch.Tensor, weight: torch.Tensor, n_bins: int
) -> dict[str, torch.Tensor]:
    """Opposite-minus-same action distance of neighbour pairs, standardised on the base distance.

    ``action``, ``base`` and ``bins`` are ``[P]`` (label-free), ``same`` and ``weight`` are ``[R, P]``.
    Within each base-distance bin the opposite-outcome mean action distance is compared with the
    same-outcome one; the bins are weighted by their opposite-outcome pair weight, so same-outcome
    pairs are reweighted to the opposite pairs' base-distance distribution. ``base_gap`` reports
    the remaining base-distance imbalance after that weighting.
    """
    onehot = torch.nn.functional.one_hot(bins, n_bins).to(action.dtype)
    opposite = (~same).to(action.dtype) * weight
    alike = same.to(action.dtype) * weight
    n_o, n_s = opposite @ onehot, alike @ onehot

    def mean(values: torch.Tensor, w: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return (w * values) @ onehot / n.clamp_min(1e-300)

    a_o, a_s = mean(action, opposite, n_o), mean(action, alike, n_s)
    b_o, b_s = mean(base, opposite, n_o), mean(base, alike, n_s)
    usable = (n_o > 0) & (n_s > 0)
    w = torch.where(usable, n_o, torch.zeros_like(n_o))
    total = w.sum(1)
    nan = torch.full_like(total, float("nan"))

    def avg(x: torch.Tensor) -> torch.Tensor:
        return torch.where(total > 0, (w * torch.where(usable, x, torch.zeros_like(x))).sum(1) / total.clamp_min(1e-300), nan)

    gap, same_mean = avg(a_o - a_s), avg(a_s)
    return {
        "gap": gap, "same_mean": same_mean,
        "relative_gap": torch.where(same_mean > 0, gap / same_mean.clamp_min(1e-300), nan),
        "opposite_mean": avg(a_o), "base_gap": avg(b_o - b_s), "base_opposite_mean": avg(b_o),
        "pairs_opposite": n_o.sum(1), "pairs_same": n_s.sum(1), "bins_used": usable.sum(1).to(action.dtype),
    }


def pair_bins(base_pair: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-count bins of the neighbour-pair base distances (defined without outcome labels)."""
    edges = np.quantile(base_pair, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, base_pair, side="right")


def conditional_statistics(
    action: np.ndarray, base: np.ndarray, query: np.ndarray, neighbor: np.ndarray, success: np.ndarray, keys: torch.Tensor,
    *, n_bins: int, bootstrap: int, permutations: int, ci_level: float, seed: int,
) -> dict[str, np.ndarray]:
    """Observed, bootstrap and permutation statistics of the standardised gap for one neighbour-pair set."""
    a = torch.as_tensor(action[query, neighbor], dtype=torch.float64)
    b = torch.as_tensor(base[query, neighbor], dtype=torch.float64)
    bins = torch.as_tensor(pair_bins(b.numpy(), n_bins))
    q, nb = torch.as_tensor(query), torch.as_tensor(neighbor)
    labels = torch.as_tensor(success)
    one = torch.ones(1, len(a), dtype=torch.float64)
    observed = standardized_gap(a, b, bins, (labels[q] == labels[nb])[None], one, n_bins)
    out = {name: value[0].numpy() for name, value in observed.items()}
    if bootstrap:
        boot = bootstrap_weights(success, bootstrap, seed)
        multiplicity = boot.ws + boot.wf
        stats = standardized_gap(a, b, bins, (labels[q] == labels[nb])[None].expand(bootstrap, -1), multiplicity[:, q] * multiplicity[:, nb], n_bins)
        lo, hi = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
        for name in ("gap", "relative_gap"):
            values = stats[name]
            out[f"{name}_boot_se"] = _nan_std(values).numpy()
            out[f"{name}_ci_lo"] = torch.nanquantile(values, lo).numpy()
            out[f"{name}_ci_hi"] = torch.nanquantile(values, hi).numpy()
    if permutations:
        perm = permuted_success(keys[:permutations], success)
        stats = standardized_gap(a, b, bins, perm[:, q] == perm[:, nb], one.expand(permutations, -1), n_bins)
        for name in ("gap", "relative_gap", "base_gap"):
            null = stats[name]
            mean, std = torch.nanmean(null, 0), _nan_std(null)
            out[f"{name}_null_mean"], out[f"{name}_null_std"] = mean.numpy(), std.numpy()
            out[f"{name}_z"] = ((observed[name][0] - mean) / std.clamp_min(1e-300)).numpy()
            out[f"{name}_p_perm"] = ((1.0 + ((null - mean).abs() >= (observed[name][0] - mean).abs()).sum(0)) / (1.0 + torch.isfinite(null).sum(0))).numpy()
        out["relative_gap_null_z"] = ((stats["relative_gap"] - torch.nanmean(stats["relative_gap"], 0)) / _nan_std(stats["relative_gap"]).clamp_min(1e-300)).numpy()
    return out


def _nan_std(x: torch.Tensor) -> torch.Tensor:
    mean = torch.nanmean(x, dim=0, keepdim=True)
    count = torch.isfinite(x).sum(0).clamp_min(2).to(x.dtype)
    return (torch.nansum((x - mean) ** 2, dim=0) / (count - 1)).sqrt()


def rerank_indices(base: np.ndarray, action: np.ndarray, local: int, take: int) -> tuple[np.ndarray, np.ndarray]:
    """``[N, take]`` neighbours chosen by the base distance alone and by action distance among the ``local`` nearest by base."""
    d = np.array(base, dtype=np.float64)
    np.fill_diagonal(d, np.inf)
    candidates = np.argsort(d, axis=1, kind="stable")[:, :local]
    inside = np.take_along_axis(action, candidates, axis=1)
    reranked = np.take_along_axis(candidates, np.argsort(inside, axis=1, kind="stable")[:, :take], axis=1)
    return candidates[:, :take], reranked


def local_gain(
    base: np.ndarray, action: np.ndarray, local: int, take: int, success: np.ndarray, keys: torch.Tensor,
    *, bootstrap: int, permutations: int, ci_level: float, seed: int,
) -> dict[str, np.ndarray]:
    """AUROC of the failure fraction among ``take`` neighbours: action re-ranked inside the base neighbourhood vs base only."""
    plain, reranked = rerank_indices(base, action, local, take)
    idx = {"base": torch.as_tensor(plain), "reranked": torch.as_tensor(reranked)}
    s = torch.as_tensor(success)

    def aurocs(labels_success: torch.Tensor, weight: torch.Tensor | None) -> dict[str, torch.Tensor]:
        fail = (~labels_success).double()
        out = {}
        for name, index in idx.items():
            if weight is None:
                fraction = fail[:, index].mean(-1)
                out[name] = auroc_scores(fraction[:, None, :], (~labels_success)[:, None, :], labels_success[:, None, :])[:, 0]
            else:
                w = weight[:, index]
                fraction = (w * fail[:, index]).sum(-1) / w.sum(-1).clamp_min(1e-300)
                out[name] = weighted_auroc(fraction[:, None, :], (weight * (~labels_success))[:, None, :], (weight * labels_success)[:, None, :])[:, 0]
        return out

    obs = aurocs(s[None], None)
    out = {"auroc_base": obs["base"].numpy(), "auroc_reranked": obs["reranked"].numpy(), "delta_auroc": (obs["reranked"] - obs["base"]).numpy()}
    if bootstrap:
        boot = bootstrap_weights(success, bootstrap, seed)
        weight = boot.ws + boot.wf
        res = aurocs(s[None].expand(bootstrap, -1), weight)
        delta = res["reranked"] - res["base"]
        out["delta_auroc_boot_se"] = _nan_std(delta[:, None]).numpy()[0:1].reshape(1)
        out["delta_auroc_ci_lo"] = torch.nanquantile(delta, (1 - ci_level) / 2).reshape(1).numpy()
        out["delta_auroc_ci_hi"] = torch.nanquantile(delta, 1 - (1 - ci_level) / 2).reshape(1).numpy()
        out["delta_auroc_boot_p"] = np.array([min(1.0, 2.0 * (1.0 + min(int((delta <= 0).sum()), int((delta >= 0).sum()))) / (1.0 + bootstrap))])
    if permutations:
        perm = permuted_success(keys[:permutations], success)
        res = aurocs(perm, None)
        null = res["reranked"] - res["base"]
        mean = torch.nanmean(null)
        out["delta_auroc_null_mean"] = mean.reshape(1).numpy()
        out["delta_auroc_null_std"] = null.std().reshape(1).numpy()
        exceed = int(((null - mean).abs() >= (torch.as_tensor(out["delta_auroc"][0]) - mean).abs()).sum())
        out["delta_auroc_p_perm"] = np.array([(1.0 + exceed) / (1.0 + permutations)])
    return out


def layout_allowed(scenes: np.ndarray) -> np.ndarray:
    return scene_pair_mask(scenes, len(scenes)).numpy()


def combos(bases: Sequence[str], actions: Sequence[str], ks: Sequence[int], scopes: Sequence[str]) -> list[Mapping[str, object]]:
    return [{"base": b, "action": a, "k": k, "scope": s} for s in scopes for b in bases for a in actions for k in ks]
