"""Divergence of failed versus successful autonomous rollouts relative to a human-demonstration reference.

Humans are a disjoint reference population, so a rollout's distance to them needs no leave-one-out.
For a channel ``k`` and the active humans, ``a_i`` is the sum of the distances of rollout ``i`` to the
humans and ``c_i`` their number, so every statistic is a ratio of weighted sums over rollouts:

* ``mean_hs`` / ``mean_hf``: mean rollout-to-human distance of successes / failures (pair weighted),
* ``rel_div = (mean_hf - mean_hs) / mean_hs`` and ``abs_div = mean_hf - mean_hs``,
* ``auroc``: failure-positive AUROC of the rollouts' mean distance to the humans (0.5: no difference).

Uncertainty and noise floors resample or shuffle whole episodes: bootstrap resamples rollouts within
each outcome and the humans, permutations relabel rollouts with the task's shared keys (humans
fixed), and a same-layout version restricts pairs to rollout-human pairs from the same kitchen layout
(its permutations stay inside layout blocks).
"""

from __future__ import annotations

import numpy as np
import torch

from open_badger.analysis.divergence.channels import (
    AnalysisOptions,
    ChannelAnalyzer,
    LabelSet,
    _nan_quantile,
    _nan_std,
    auroc_scores,
    permuted_success,
    seed_for,
)


def human_pair_statistics(d: torch.Tensor) -> dict[str, np.ndarray]:
    """Mean and pair standard deviation of the human-human distances of ``[Tc, nH, nH]`` channels."""
    d = d.double()
    n = d.shape[1]
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=d.device), diagonal=1)
    values = d[:, upper]
    return {"mean_hh": values.mean(1).cpu().numpy(), "pair_std_hh": values.std(1, unbiased=False).cpu().numpy()}


class ReferenceAnalyzer(ChannelAnalyzer):
    """Outcome divergence of rollouts measured through their distances to a human reference population."""

    def __init__(
        self, success: np.ndarray, keys: torch.Tensor, options: AnalysisOptions, device: torch.device, *, humans: int,
        rollout_scenes: np.ndarray | None = None, human_scenes: np.ndarray | None = None, halves: np.ndarray | None = None,
        seed: int = 0, channels: int,
    ) -> None:
        super().__init__(success, keys, options, device, scenes=None, halves=halves, seed=seed, channels=channels, knn=False)
        self.humans = humans
        generator = torch.Generator().manual_seed(seed_for(seed, "human-boot"))
        draws = torch.randint(humans, (max(options.bootstrap, 1), humans), generator=generator)
        self.human_weights = torch.zeros(draws.shape[0], humans, dtype=torch.float64).scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float64))
        self.scene_mask: torch.Tensor | None = None
        self.scene_labels: LabelSet | None = None
        self.scene_counts: dict[str, int] = {}
        if rollout_scenes is not None and human_scenes is not None and options.scene_key:
            same = torch.as_tensor(np.asarray(rollout_scenes)[:, None] == np.asarray(human_scenes)[None, :])
            s = torch.as_tensor(self.success)
            self.scene_counts = {"scene_pairs_hs": int(same[s].sum()), "scene_pairs_hf": int(same[~s].sum())}
            if min(self.scene_counts.values()) >= options.min_scene_pairs:
                self.scene_mask = same.double()
                if options.permutations:
                    blocked = permuted_success(keys[: options.permutations], self.success, np.asarray(rollout_scenes))
                    self.scene_labels = LabelSet(blocked.double(), (~blocked).double(), True)

    @staticmethod
    def _means(a: torch.Tensor, c: torch.Tensor, labels: LabelSet, second: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        s, f = labels.ws.to(a), labels.wf.to(a)
        n_s, n_f = (s @ c)[:, None], (f @ c)[:, None]
        nan = torch.full((s.shape[0], a.shape[0]), float("nan"), dtype=a.dtype, device=a.device)
        out = {
            "mean_hs": torch.where(n_s > 0, (s @ a.T) / n_s.clamp_min(1e-300), nan),
            "mean_hf": torch.where(n_f > 0, (f @ a.T) / n_f.clamp_min(1e-300), nan),
        }
        if second is not None:
            out["msq_hs"] = torch.where(n_s > 0, (s @ second.T) / n_s.clamp_min(1e-300), nan)
            out["msq_hf"] = torch.where(n_f > 0, (f @ second.T) / n_f.clamp_min(1e-300), nan)
        return out

    @staticmethod
    def _divergence(means: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        absolute = means["mean_hf"] - means["mean_hs"]
        relative = torch.where(means["mean_hs"] > 0, absolute / means["mean_hs"].clamp_min(1e-300), torch.full_like(absolute, float("nan")))
        return {"abs_div": absolute, "rel_div": relative}

    def _auroc(self, score: torch.Tensor, labels: LabelSet) -> torch.Tensor:
        s, f = labels.ws > 0, labels.wf > 0
        expanded = score[None].expand(s.shape[0], -1, -1).to(self.device)
        return auroc_scores(expanded, f[:, None, :].to(self.device), s[:, None, :].to(self.device))

    def process(self, distances: torch.Tensor, sl: slice, valid: np.ndarray | None = None) -> None:
        """``distances`` is ``[Tc, nRollouts, nHumans]``."""
        self._valid = None if valid is None else torch.as_tensor(valid, device=self.device)
        d = distances.to(self.device).double()
        n_humans = d.shape[2]
        ones = torch.ones(d.shape[1], n_humans, dtype=torch.float64, device=self.device)
        a, a2, c = d.sum(-1), (d * d).sum(-1), ones.sum(-1)
        score = a / c
        obs = self._means(a, c, self.observed, a2)
        div = self._divergence(obs)
        for key in ("mean_hs", "mean_hf"):
            self._put(key, obs[key][0], sl)
            self._put("pair_std_" + key[5:], (obs["msq_" + key[5:]][0] - obs[key][0] ** 2).clamp_min(0).sqrt(), sl)
        self._put("within", obs["mean_hs"][0], sl)
        for key, value in div.items():
            self._put(key, value[0], sl)
        auroc = self._auroc(score, self.observed)[0]
        self._put("auroc", auroc, sl)
        if self.bootstrap is not None:
            u = self.human_weights.to(self.device)
            a_r, c_r = torch.einsum("tih,rh->rti", d, u), torch.einsum("ih,rh->ri", ones, u)
            ws, wf = self.bootstrap.ws.to(self.device), self.bootstrap.wf.to(self.device)
            mean_s = torch.einsum("rti,ri->rt", a_r, ws) / torch.einsum("ri,ri->r", c_r, ws)[:, None]
            mean_f = torch.einsum("rti,ri->rt", a_r, wf) / torch.einsum("ri,ri->r", c_r, wf)[:, None]
            boot = self._divergence({"mean_hs": mean_s, "mean_hf": mean_f})
            lo, hi = (1 - self.options.ci_level) / 2, 1 - (1 - self.options.ci_level) / 2
            for key, values in {"mean_hs": mean_s, "mean_hf": mean_f, **boot}.items():
                self._put(f"{key}_boot_se", _nan_std(values, 0), sl)
                if key in boot:
                    self._put(f"{key}_ci_lo", _nan_quantile(values, [lo])[0], sl)
                    self._put(f"{key}_ci_hi", _nan_quantile(values, [hi])[0], sl)
        if self.permuted is not None:
            perm = self._divergence(self._means(a, c, self.permuted))
            self._null_summary("rel_div", div["rel_div"][0], perm["rel_div"], sl)
            self._null_summary("auroc", auroc, self._auroc(score, self.permuted), sl, 0.5)
        if self.halves is not None:
            half = self._divergence(self._means(a, c, self.halves))
            self._put("half_rel_div", half["rel_div"], sl)
            self._put("half_auroc", self._auroc(score, self.halves), sl)
        if self.matched is not None:
            matched = self._divergence(self._means(a, c, self.matched))["rel_div"]
            matched_auroc = self._auroc(score, self.matched)
            self._put("matched_rel_div_mean", torch.nanmean(matched, 0), sl)
            self._put("matched_rel_div_std", _nan_std(matched, 0), sl)
            self._put("matched_auroc_mean", torch.nanmean(matched_auroc, 0), sl)
            self._put("matched_auroc_std", _nan_std(matched_auroc, 0), sl)
        if self.scene_mask is not None:
            m = self.scene_mask.to(self.device)
            a_s, c_s = (d * m).sum(-1), m.sum(-1)
            same = self._divergence(self._means(a_s, c_s, self.observed))
            self._put("scene_rel_div", same["rel_div"][0], sl)
            self._put("scene_abs_div", same["abs_div"][0], sl)
            if self.scene_labels is not None:
                null = self._divergence(self._means(a_s, c_s, self.scene_labels))["rel_div"]
                mean, std = torch.nanmean(null, 0), _nan_std(null, 0)
                self._put("scene_rel_div_null_mean", mean, sl)
                self._put("scene_rel_div_null_std", std, sl)
                self._put("scene_rel_div_z", (same["rel_div"][0] - mean) / std.clamp_min(1e-300), sl)
                exceed = (null.abs() >= same["rel_div"][0].abs()[None]).sum(0).to(mean.dtype)
                self._put("scene_rel_div_p_perm", (1.0 + exceed) / (1.0 + torch.isfinite(null).sum(0)), sl)
