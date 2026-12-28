"""Prequential (test-then-train) evaluation of routers on a drifting query stream.

The stream (drift_stream.py) starts from a warm start on llmrouter_generic/train
and moves through scenario phases. In every window the current router routes the
window's queries, each choice is scored by replaying the recorded outcome, then
the outcomes of all models are revealed and the strategy adapts (or not).

Examples:
    # Defaults from configs/drift.yaml (5 seeds, (alpha, beta) = (1, 0) and (0.8, 0.2))
    python run_drift.py

    # Quick look: one seed, kNN and Elo, performance only
    python run_drift.py --routers knnrouter,elorouter --seeds 1 --alpha 1 --beta 0

    # Reproduce the repo's label rule (first maximum in file order) for comparison
    python run_drift.py --label-rule repo --run-name drift_repo_labels

Writes results/drift/<run>_a<alpha>_b<beta>.json and results/drift/<run>_summary.csv.
"""

import os

# Pin BLAS / OpenMP threads before numpy and torch load (results depend on thread count)
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import contextlib
import csv
import json
import random
import sys
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from drift_stream import (  # noqa: E402
    LABEL_RULES, build_stream, label_choice, reward_matrix, stream_windows, training_rows,
)
from run_pipeline import build_config, train_router, write_yaml  # noqa: E402

LEARNED_ROUTERS = ("knnrouter", "mlprouter", "mfrouter", "elorouter", "svmrouter", "knnreg")
INCREMENTAL_ROUTERS = {"knnreg", "knnrouter", "mlprouter", "mfrouter", "elorouter"}
REFERENCES = ("oracle", "best_fixed_phase", "largest_llm", "smallest_llm")
RUN_KEYS = ("strategy", "router", "seed", "warm_fit_seconds", "windows", "stream", "heldout",
            "heldout_trace", "adaptation_delay", "forgetting", "update_seconds")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextlib.contextmanager
def quiet(enabled=True):
    """Silence the routers' progress prints."""
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        yield


@dataclass
class Context:
    stream: object
    reward: np.ndarray
    alpha: float
    beta: float
    label_rule: str
    hparams: dict
    workdir: str
    emb_path: str
    llm_path: str
    device: str = "cpu"
    quiet: bool = True

    def __post_init__(self):
        self.model_index = {m: i for i, m in enumerate(self.stream.models)}


# ── Policies ─────────────────────────────────────────────────────────────
class FixedPolicy:
    """Reference policy: a fixed rule per item, never updated."""
    version = 0

    def __init__(self, choose):
        self.choose = choose

    def start(self, warm_order):
        pass

    def predict(self, gids, phase):
        return self.choose(np.asarray(gids), phase)

    def reveal(self, gids, seen, window_number):
        pass


class TrackerPolicy:
    """Router-free baseline: route every query to the model with the highest running mean reward.

    The per-model mean starts from the warm-start mean reward. After each window
    (full feedback) it becomes gamma * mean + (1 - gamma) * window mean; with
    gamma None it is the plain mean over everything seen so far (the tracker's
    retrain-on-all analogue), and gamma = 1 never moves (static). Ties go to the
    model with the lowest warm-start mean cost.
    """

    def __init__(self, ctx, gamma):
        self.ctx, self.gamma = ctx, gamma
        self.version = 0

    def _pick(self):
        tied = np.flatnonzero(self.mean >= self.mean.max() - 1e-12)
        self.choice = int(tied[np.argmin(self.tiebreak[tied])])

    def start(self, warm_order):
        warm = self.ctx.stream.warm
        self.mean = self.ctx.reward[warm].mean(axis=0)
        self.count = len(warm)
        self.tiebreak = self.ctx.stream.cost[warm].mean(axis=0)
        self._pick()

    def reveal(self, gids, seen, window_number):
        window = self.ctx.reward[gids]
        if self.gamma is None:
            self.mean = (self.mean * self.count + window.sum(axis=0)) / (self.count + len(gids))
            self.count += len(gids)
        else:
            self.mean = self.gamma * self.mean + (1 - self.gamma) * window.mean(axis=0)
        self.version += 1
        self._pick()

    def predict(self, gids, phase=None):
        return np.full(len(gids), self.choice, dtype=int)


def tracker_policies(ctx, gammas):
    out = {"tracker:static": TrackerPolicy(ctx, 1.0),
           "tracker:retrain_all": TrackerPolicy(ctx, None)}
    out.update({f"tracker:g{float(g)}": TrackerPolicy(ctx, float(g)) for g in gammas})
    return out


class KNNRewardPolicy:
    """Cosine neighbours predict the full vector of observed rewards."""

    def __init__(self, ctx, mode="static", every=1):
        if mode not in {"static", "incremental", "retrain_all"}:
            raise ValueError(f"knnreg does not support strategy {mode!r}; use static, incremental or retrain_all")
        self.ctx, self.mode, self.every = ctx, mode, every
        cfg = build_config("knnrouter", "drift", ctx.alpha, ctx.beta)
        self.k = int((ctx.hparams.get("knnrouter") or {}).get(
            "n_neighbors", cfg["hparam"].get("n_neighbors", 5)))
        self.version = 0
        self.tiebreak = ctx.stream.cost[ctx.stream.warm].mean(axis=0)

    def fit(self, gids):
        from sklearn.neighbors import NearestNeighbors
        self.gids = np.asarray(gids, dtype=int).copy()
        self.neighbours = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1)
        self.neighbours.fit(self.ctx.stream.embeddings[self.gids].numpy())
        self.version += 1

    def start(self, warm_order):
        self.fit(warm_order)

    def reveal(self, gids, seen, window_number):
        if self.mode == "incremental":
            self.fit(np.concatenate([self.gids, gids]))
        elif self.mode == "retrain_all" and window_number % self.every == 0:
            self.fit(seen)

    def predict(self, gids, phase=None):
        choices = []
        for batch in np.array_split(np.asarray(gids, dtype=int), max(1, (len(gids) + 255) // 256)):
            if not len(batch):
                continue
            neighbours = self.neighbours.kneighbors(
                self.ctx.stream.embeddings[batch].numpy(),
                n_neighbors=min(self.k, len(self.gids)), return_distance=False)
            predicted = self.ctx.reward[self.gids[neighbours]].mean(axis=1)
            tied = predicted >= predicted.max(axis=1, keepdims=True) - 1e-12
            choices.extend(np.where(tied, self.tiebreak, np.inf).argmin(axis=1))
        return np.asarray(choices, dtype=int)


class LearnedPolicy:
    """A repo router trained on replayed rows; mode = static | retrain_all | retrain_slide | incremental."""

    def __init__(self, ctx, router, tag, mode="static", every=1, slide=1000):
        self.ctx, self.router, self.tag = ctx, router, tag
        self.mode, self.every, self.slide = mode, every, slide
        self.version = 0
        self.r = self.trainer = None

    def _config(self, train_path):
        ctx = self.ctx
        cfg = build_config(self.router, "drift", ctx.alpha, ctx.beta, train_path=train_path)
        save = os.path.join(ctx.workdir, f"{self.tag}.model")  # absolute: never under llmrouter/
        cfg["data_path"] = {"routing_data_train": train_path,
                            "query_embedding_data": ctx.emb_path, "llm_data": ctx.llm_path}
        cfg["model_path"] = {"ini_model_path": "", "save_model_path": save, "load_model_path": save}
        cfg["hparam"].update(ctx.hparams.get(self.router) or {})
        if self.router == "mlprouter":
            cfg["hparam"]["include_pool_models"] = True
        if self.router == "mfrouter":
            cfg["hparam"]["text_dim"] = int(ctx.stream.embeddings.shape[1])
        return cfg

    def fit(self, gids):
        from llmrouter.cli.router_train import ROUTER_TRAINER_REGISTRY
        ctx = self.ctx
        train_path = os.path.join(ctx.workdir, f"{self.tag}.jsonl")
        training_rows(ctx.stream, ctx.reward, gids, ctx.label_rule).to_json(
            train_path, orient="records", lines=True)
        yaml_path = write_yaml(self._config(train_path))
        try:
            router_cls, trainer_cls = ROUTER_TRAINER_REGISTRY[self.router]
            with quiet(ctx.quiet):
                self.r = router_cls(yaml_path)
                self.trainer = trainer_cls(router=self.r, device=ctx.device)
                self.trainer.train()
        finally:
            os.unlink(yaml_path)
        self.version += 1

    def start(self, warm_order):
        self.fit(warm_order)

    def reveal(self, gids, seen, window_number):
        if self.mode == "incremental":
            with quiet(self.ctx.quiet):
                self.trainer.update(training_rows(self.ctx.stream, self.ctx.reward, gids,
                                                  self.ctx.label_rule))
            self.version += 1
        elif self.mode in ("retrain_all", "retrain_slide") and window_number % self.every == 0:
            self.fit(np.asarray(seen if self.mode == "retrain_all" else seen[-self.slide:]))

    def predict(self, gids, phase=None):
        X = self.ctx.stream.embeddings[np.asarray(gids)]
        t, name = self.trainer, self.router
        if name in ("knnrouter", "svmrouter"):
            names = t.model.predict(X.numpy())
        elif name == "mlprouter":
            names = [self.r.idx_to_model[int(i)] for i in t.model.predict(X.to(self.ctx.device))]
        elif name == "mfrouter":
            with torch.no_grad():
                scores = torch.stack([t.model.score_all(t.model.project_text(x.to(self.ctx.device)))
                                      for x in X])
            names = [self.r.idx_to_model[int(i)] for i in scores.argmax(dim=1)]
        elif name == "elorouter":
            names = [t.elo_scores.idxmax()] * len(X)
        else:
            raise ValueError(f"unsupported router {name}")
        return np.array([self.ctx.model_index[n] for n in names], dtype=int)


def baseline_model(ctx, router):
    """Model picked by largest_llm / smallest_llm (size metadata in default_llm.json)."""
    cfg = build_config(router, "drift", ctx.alpha, ctx.beta)
    cfg["data_path"] = {"llm_data": ctx.llm_path}
    yaml_path = write_yaml(cfg)
    try:
        with quiet(ctx.quiet):
            return train_router(router, cfg, yaml_path, ctx.device).route_single(
                {"query": "probe"})["model_name"]
    finally:
        os.unlink(yaml_path)


def best_fixed_per_phase(ctx):
    """Hindsight best single model on each phase's stream items."""
    return [int(np.argmax(ctx.reward[p.stream].sum(axis=0))) for p in ctx.stream.phases]


def reference_policies(ctx, best_fixed):
    largest = ctx.model_index[baseline_model(ctx, "largest_llm")]
    smallest = ctx.model_index[baseline_model(ctx, "smallest_llm")]
    refs = {
        "ref:oracle": FixedPolicy(lambda g, p: label_choice(ctx.stream, ctx.reward, g)),
        "ref:best_fixed_phase": FixedPolicy(lambda g, p: np.full(len(g), best_fixed[p])),
        "ref:largest_llm": FixedPolicy(lambda g, p: np.full(len(g), largest)),
        "ref:smallest_llm": FixedPolicy(lambda g, p: np.full(len(g), smallest)),
    }
    metadata = {"largest_llm": ctx.stream.models[largest], "smallest_llm": ctx.stream.models[smallest]}
    if ctx.stream.stream_mode == "interleaved":
        refs["ref:best_fixed"] = refs.pop("ref:best_fixed_phase")
        gids = ctx.stream.phases[0].stream
        scenarios = np.asarray([k.split("|")[0] for k in ctx.stream.keys])
        best = {s: int(np.argmax(ctx.reward[gids[scenarios[gids] == s]].sum(axis=0)))
                for s in sorted(set(scenarios[gids]))}
        ctx.domain_choice = np.asarray([best.get(s, best_fixed[0]) for s in scenarios])
        refs["ref:best_fixed_domain"] = FixedPolicy(lambda g, p: ctx.domain_choice[g])
        metadata["best_fixed_per_domain"] = {s: ctx.stream.models[m] for s, m in best.items()}
    return refs, metadata


def strategy_names(router, strategies, retrain_every):
    out = []
    for s in strategies:
        if s.startswith("retrain_"):
            out += [f"{s}_R{r}" for r in retrain_every]
        elif s == "incremental" and router not in INCREMENTAL_ROUTERS:
            raise ValueError(f"{router} has no incremental update; use retrain_* strategies")
        else:
            out.append(s)
    return out


def make_policy(ctx, router, strategy, tag, slide):
    if router == "knnreg":
        if strategy.startswith("retrain_all_R"):
            return KNNRewardPolicy(ctx, "retrain_all", int(strategy.rsplit("_R", 1)[1]))
        return KNNRewardPolicy(ctx, strategy)
    if strategy.startswith("retrain_"):
        mode, every = strategy.rsplit("_R", 1)
        return LearnedPolicy(ctx, router, tag, mode, int(every), slide)
    return LearnedPolicy(ctx, router, tag, strategy)


# ── One prequential pass ─────────────────────────────────────────────────
def run_policy(ctx, policy, windows, warm_order, best_fixed):
    """Test-then-train over ``windows``; returns the run metrics and per-item held-out rewards."""
    stream, R = ctx.stream, ctx.reward
    mixed = stream.stream_mode == "interleaved"
    phases = stream.heldout_phases if mixed else stream.phases
    cache = {}

    def heldout(pi):
        key = (pi, policy.version)
        if key not in cache:
            g = phases[pi].heldout
            cache[key] = R[g, policy.predict(g, 0 if mixed else pi)]
        return cache[key]

    def checkpoint():
        items = {phases[j].name: heldout(j) for j in range(len(phases))}
        return {k: float(v.mean()) for k, v in items.items()}, items

    t0 = time.perf_counter()
    policy.start(warm_order)
    warm_fit = time.perf_counter() - t0
    heldout_means, heldout_items = {}, {}
    heldout_means["start"], heldout_items["start"] = checkpoint()

    seen = list(warm_order)
    trace = {p.name: [] for p in phases}
    rows = []
    cum_bf = cum_or = 0.0
    into_phase = 0
    for w, (pi, g) in enumerate(windows, 1):
        name = stream.phases[pi].name
        if not mixed and (w == 1 or windows[w - 2][0] != pi):
            into_phase = 0
            trace[name].append([0, float(heldout(pi).mean())])
        choice = policy.predict(g, pi)
        r = R[g, choice]
        cum_bf += float((R[g, best_fixed[pi]] - r).sum())
        cum_or += float((R[g].max(axis=1) - r).sum())
        seen.extend(int(i) for i in g)
        t1 = time.perf_counter()
        policy.reveal(g, seen, w)
        dt = time.perf_counter() - t1
        into_phase += len(g)
        if not mixed:
            trace[name].append([into_phase, float(heldout(pi).mean())])
        rows.append({
            "window": w, "phase": name, "n": int(len(g)),
            "perf": float(stream.perf[g, choice].mean()),
            "cost": float(stream.cost[g, choice].mean()),
            "reward": float(r.mean()), "reward_sum": float(r.sum()),
            "update_seconds": dt,
            "regret_best_fixed": cum_bf, "regret_oracle": cum_or, "regret_retrain_all": None,
        })
        if mixed:
            previous = rows[-2].get("regret_best_fixed_domain", 0.0) if len(rows) > 1 else 0.0
            rows[-1]["regret_best_fixed_domain"] = previous + float((R[g, ctx.domain_choice[g]] - r).sum())
            if w % 10 == 0 or w == len(windows):
                cp = "MIX" if w == len(windows) else f"window_{w}"
                heldout_means[cp], heldout_items[cp] = checkpoint()
                for p in phases:
                    trace[p.name].append([w, heldout_means[cp][p.name]])
        elif w == len(windows) or windows[w][0] != pi:
            heldout_means[name], heldout_items[name] = checkpoint()

    n = sum(x["n"] for x in rows)
    updates = [x["update_seconds"] for x in rows]
    run = {
        "warm_fit_seconds": warm_fit,
        "windows": rows,
        "stream": {
            "mean_perf": sum(x["perf"] * x["n"] for x in rows) / n,
            "mean_cost": sum(x["cost"] * x["n"] for x in rows) / n,
            "mean_reward": sum(x["reward_sum"] for x in rows) / n,
            "cum_regret_best_fixed": cum_bf, "cum_regret_oracle": cum_or,
            "cum_regret_retrain_all": None,
        },
        "heldout": heldout_means,
        "heldout_trace": trace,
        "update_seconds": {"mean": float(np.mean(updates)), "max": float(np.max(updates)),
                           "total": float(np.sum(updates))},
    }
    if mixed:
        run["stream"]["cum_regret_best_fixed_domain"] = rows[-1]["regret_best_fixed_domain"]
    return run, heldout_items


def control_phase(stream):
    return next((p.name for p in stream.phases if p.control), stream.phases[0].name)


def forgetting(run, stream):
    """Change in reward on the control (generic) held-out set."""
    ctrl, h = control_phase(stream), run["heldout"]
    last = stream.phases[-1].name
    return {"set": ctrl, "start": h["start"][ctrl], "after_control": h[ctrl][ctrl],
            "end": h[last][ctrl], "change_vs_start": h[last][ctrl] - h["start"][ctrl],
            "change_vs_control": h[last][ctrl] - h[ctrl][ctrl]}


def adaptation_delay(run, static_run, indomain, fraction):
    """Queries after each phase boundary until the phase's held-out reward closes ``fraction``
    of the gap between the static router and the in-domain offline router. ``windows`` counts
    the windows of the phase seen before the target is met (0 = already met at the boundary)."""
    out = {}
    for name, trace in run["heldout_trace"].items():
        static = static_run["heldout"]["start"][name]
        ind = indomain[name]
        entry = {"static": static, "indomain": ind, "target": None, "queries": None,
                 "windows": None}
        if ind - static <= 0:
            entry["status"] = "no gap"
        else:
            entry["target"] = static + fraction * (ind - static)
            hit = next((i for i, (_, r) in enumerate(trace) if r >= entry["target"]), None)
            entry["status"] = "reached" if hit is not None else "not reached"
            if hit is not None:
                entry["queries"], entry["windows"] = trace[hit][0], hit
        out[name] = entry
    return out


def add_retrain_regret(runs, reference):
    """Cumulative regret per window against the retrain-on-all-seen router's choices."""
    ref = [x["reward_sum"] for x in reference["windows"]]
    for run in runs:
        cum = 0.0
        for x, rr in zip(run["windows"], ref):
            cum += rr - x["reward_sum"]
            x["regret_retrain_all"] = cum
        run["stream"]["cum_regret_retrain_all"] = cum


# ── Confidence intervals ─────────────────────────────────────────────────
def bootstrap_ci(values, n_boot, rng):
    """Percentile 95% CI of the mean; degenerate [v, v] for a single value."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    if len(v) == 1:
        return [float(v[0]), float(v[0])]
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _stat(values, n_boot, rng):
    v = [x for x in values if x is not None]
    return {"mean": float(np.mean(v)) if v else None, "ci95_seeds": bootstrap_ci(v, n_boot, rng)}


def summarise(runs, items, stream, n_boot):
    """Aggregate one strategy over seeds: CIs over seeds, and over held-out queries
    (per-query rewards averaged over seeds, then resampled)."""
    rng = np.random.default_rng(0)
    last, ctrl = stream.phases[-1].name, control_phase(stream)
    out = {"n_seeds": len(runs)}
    for key in ("mean_reward", "mean_perf", "mean_cost", "cum_regret_best_fixed",
                "cum_regret_oracle", "cum_regret_retrain_all"):
        out[key] = _stat([r["stream"][key] for r in runs], n_boot, rng)
    if stream.stream_mode == "interleaved":
        out["cum_regret_best_fixed_domain"] = _stat(
            [r["stream"]["cum_regret_best_fixed_domain"] for r in runs], n_boot, rng)
    out["update_seconds_mean"] = _stat([r["update_seconds"]["mean"] for r in runs], n_boot, rng)
    out["heldout"] = {}
    for cp in runs[0]["heldout"]:
        out["heldout"][cp] = {}
        for p in (stream.heldout_phases or stream.phases):
            per_query = np.mean([it[cp][p.name] for it in items], axis=0)
            out["heldout"][cp][p.name] = {
                **_stat([r["heldout"][cp][p.name] for r in runs], n_boot, rng),
                "ci95_queries": bootstrap_ci(per_query, n_boot, rng)}
    forgetting_bases = (() if stream.stream_mode == "interleaved" else
                        (("change_vs_start", "start"), ("change_vs_control", ctrl)))
    for key, base in forgetting_bases:
        diff = np.mean([it[last][ctrl] - it[base][ctrl] for it in items], axis=0)
        out[f"forgetting_{key}"] = {**_stat([r["forgetting"][key] for r in runs], n_boot, rng),
                                    "ci95_queries": bootstrap_ci(diff, n_boot, rng)}
    if runs[0].get("adaptation_delay") is not None:
        out["adaptation_delay"] = {}
        for p in stream.phases:
            d = [r["adaptation_delay"][p.name] for r in runs]
            reached = [x for x in d if x["status"] == "reached"]
            out["adaptation_delay"][p.name] = {
                "statuses": [x["status"] for x in d], "reached": len(reached), "of": len(d),
                "queries": _stat([x["queries"] for x in reached], n_boot, rng) if reached else None,
                "windows": _stat([x["windows"] for x in reached], n_boot, rng) if reached else None}
    return out


# ── Driver ───────────────────────────────────────────────────────────────
def run_weights(cfg, stream, alpha, beta, routers, seeds, label_rule, workdir, emb_path,
                llm_path, device, verbose, log=print):
    reward, bounds = reward_matrix(stream, alpha, beta)
    ctx = Context(stream, reward, alpha, beta, label_rule, cfg.get("hparams") or {}, workdir,
                  emb_path, llm_path, device, quiet=not verbose)
    best_fixed = best_fixed_per_phase(ctx)
    refs, baselines = reference_policies(ctx, best_fixed)
    window, slide = int(cfg["window"]), int(cfg.get("slide_size", 1000))
    retrain_every = [int(r) for r in cfg.get("retrain_every", [1, 5])]
    fraction, n_boot = float(cfg.get("delay_fraction", 0.9)), int(cfg.get("bootstrap", 2000))

    runs, items, indomain_all = {}, {}, {}
    for seed in seeds:
        windows = stream_windows(stream, seed, window)
        warm_order = np.random.default_rng(seed).permutation(stream.warm)
        seed_runs = {}
        for name, policy in refs.items():
            seed_all(seed)
            seed_runs[name], items_ = run_policy(ctx, policy, windows, warm_order, best_fixed)
            seed_runs[name]["adaptation_delay"] = None
            items.setdefault(name, []).append(items_)
        # Trackers: the in-domain reference is the phase's best fixed model
        tracker_indomain = {p.name: float(reward[p.heldout, m].mean())
                            for p, m in zip(stream.phases, best_fixed)}
        indomain_all.setdefault("tracker", {}).setdefault(seed, tracker_indomain)
        trackers = tracker_policies(ctx, cfg.get("tracker_gammas", [0.5, 0.8, 0.95]))
        for name, policy in trackers.items():
            seed_runs[name], items_ = run_policy(ctx, policy, windows, warm_order, best_fixed)
            items.setdefault(name, []).append(items_)
        mine = [seed_runs[n] for n in trackers]
        add_retrain_regret(mine, seed_runs["tracker:retrain_all"])
        for run in mine:
            run["adaptation_delay"] = (
                None if stream.stream_mode == "interleaved" else
                adaptation_delay(run, seed_runs["tracker:static"], tracker_indomain, fraction))
        for router in routers:
            indomain = {}
            for p in ([] if stream.stream_mode == "interleaved" else stream.phases):
                seed_all(seed)
                pol = make_policy(ctx, router, "static", f"{router}_indomain_{p.name}_s{seed}", slide)
                pol.fit(np.random.default_rng(seed).permutation(p.stream))
                indomain[p.name] = float(reward[p.heldout, pol.predict(p.heldout)].mean())
            indomain_all.setdefault(router, {}).setdefault(seed, indomain)
            names = (["static", "incremental", "retrain_all_R1"] if router == "knnreg" else
                     strategy_names(router, cfg["strategies"][router], retrain_every))
            for strategy in names:
                full = f"{router}:{strategy}"
                seed_all(seed)
                t0 = time.perf_counter()
                policy = make_policy(ctx, router, strategy, f"{router}_{strategy}_s{seed}", slide)
                seed_runs[full], items_ = run_policy(ctx, policy, windows, warm_order, best_fixed)
                items.setdefault(full, []).append(items_)
                log(f"[run] a={alpha} b={beta} seed={seed} {full}: "
                    f"stream reward={seed_runs[full]['stream']['mean_reward']:.4f} "
                    f"({time.perf_counter() - t0:.1f}s)")
            static = seed_runs.get(f"{router}:static")
            ref_name = f"{router}:retrain_all_R{1 if router == 'knnreg' else min(retrain_every)}"
            mine = [seed_runs[f"{router}:{s}"] for s in names]
            if ref_name in seed_runs:
                add_retrain_regret(mine, seed_runs[ref_name])
            for run in mine:
                run["adaptation_delay"] = (adaptation_delay(run, static, indomain, fraction)
                                           if static and stream.stream_mode == "blocks" else None)
        for name, run in seed_runs.items():
            run["strategy"], run["seed"] = name, seed
            run["router"] = name.split(":")[0] if not name.startswith("ref:") else None
            if stream.stream_mode == "interleaved":
                run.pop("adaptation_delay", None)
            else:
                run["forgetting"] = forgetting(run, stream)
            runs.setdefault(name, []).append(run)

    summary = {name: summarise(rs, items[name], stream, n_boot) for name, rs in runs.items()}
    report = {
        "config": {"stream_mode": stream.stream_mode, "alpha": alpha, "beta": beta,
                   "label_rule": label_rule, "seeds": list(seeds),
                   "routers": list(routers), "window": window, "slide_size": slide,
                   "retrain_every": retrain_every, "delay_fraction": fraction,
                   "bootstrap": n_boot, "hparams": ctx.hparams},
        "data": {"models": stream.models, "n_warm": int(len(stream.warm)),
                 "phases": [{"name": p.name, "scenarios": p.scenarios, "n_stream": int(len(p.stream)),
                             "n_heldout": int(len(p.heldout)), "control": p.control,
                             "recurrence": p.recurrence} for p in stream.phases],
                 "leakage": stream.leakage, "reward_bounds": list(bounds)},
        "references": {"best_fixed_per_phase": {p.name: stream.models[m]
                                                for p, m in zip(stream.phases, best_fixed)},
                       **baselines},
        "indomain_heldout_reward": {r: {str(s): v for s, v in d.items()}
                                    for r, d in indomain_all.items()},
        "runs": [run for rs in runs.values() for run in rs],
        "summary": summary,
    }
    if stream.stream_mode == "interleaved":
        report["data"]["heldout_sets"] = {
            p.name: {"scenarios": p.scenarios, "n_heldout": int(len(p.heldout))}
            for p in stream.heldout_phases}
        report["indomain_heldout_reward"] = {}
    return report


def _fmt_delay(d):
    if d is None:
        return ""
    if d["reached"]:
        return (f"{d['reached']}/{d['of']} reached, mean {d['queries']['mean']:.0f} queries "
                f"({d['windows']['mean']:.1f} windows)")
    return "no gap" if all(s == "no gap" for s in d["statuses"]) else f"0/{d['of']} reached"


def summary_rows(report):
    rows = []
    last = report["data"]["phases"][-1]["name"]
    for name, s in report["summary"].items():
        row = {"alpha": report["config"]["alpha"], "beta": report["config"]["beta"],
               "label_rule": report["config"]["label_rule"], "strategy": name,
               "n_seeds": s["n_seeds"]}
        for key in ("mean_reward", "mean_perf", "mean_cost", "cum_regret_best_fixed",
                    "cum_regret_oracle", "cum_regret_retrain_all", "update_seconds_mean"):
            row[key] = s[key]["mean"]
            ci = s[key]["ci95_seeds"]
            row[f"{key}_lo"], row[f"{key}_hi"] = ci if ci else (None, None)
        for p, v in s["heldout"][last].items():
            row[f"heldout_end_{p}"] = v["mean"]
        if "cum_regret_best_fixed_domain" in s:
            row["cum_regret_best_fixed_domain"] = s["cum_regret_best_fixed_domain"]["mean"]
        f = s.get("forgetting_change_vs_start")
        if f is None:
            rows.append(row)
            continue
        row["forgetting_change_vs_start"] = f["mean"]
        row["forgetting_lo_queries"], row["forgetting_hi_queries"] = f["ci95_queries"]
        for p, d in (s.get("adaptation_delay") or {}).items():
            row[f"delay_{p}"] = _fmt_delay(d)
        rows.append(row)
    return rows


def run(cfg, data_dir, pool_dir, out_dir, run_name, routers, seeds, weights, label_rule,
        device="cpu", verbose=False, log=print):
    torch.set_num_threads(1)
    data_dir, pool_dir, out_dir = map(os.path.abspath, (data_dir, pool_dir, out_dir))
    bad = [r for r in routers if r not in LEARNED_ROUTERS or (r != "knnreg" and r not in cfg["strategies"])]
    if bad:
        raise ValueError(f"unknown or unconfigured routers: {bad}")
    if cfg.get("stream_mode") == "interleaved":
        run_name += "_interleaved"
    stream = build_stream(cfg, data_dir, pool_dir, log=log)
    log(f"[stream] warm={len(stream.warm)} " + " ".join(
        f"{p.name}={len(p.stream)}/heldout {len(p.heldout)}" for p in stream.phases))
    os.makedirs(out_dir, exist_ok=True)
    reports, csv_rows = [], []
    with tempfile.TemporaryDirectory() as workdir:
        emb_path = os.path.join(workdir, "embeddings.pt")
        torch.save(stream.embeddings, emb_path)
        for alpha, beta in weights:
            report = run_weights(cfg, stream, float(alpha), float(beta), routers, seeds,
                                 label_rule, workdir, emb_path,
                                 os.path.join(pool_dir, "default_llm.json"), device, verbose, log)
            path = os.path.join(out_dir, f"{run_name}_a{float(alpha)}_b{float(beta)}.json")
            with open(path, "w") as f:
                json.dump(report, f, indent=1)
            log(f"[done] {path}")
            reports.append(report)
            csv_rows += summary_rows(report)
    csv_path = os.path.join(out_dir, f"{run_name}_summary.csv")
    fields = list(dict.fromkeys(k for r in csv_rows for k in r))
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    log(f"[done] {csv_path}")
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.path.join(HERE, "configs", "drift.yaml"))
    parser.add_argument("--data-dir", help="default: data_dir from the config")
    parser.add_argument("--pool-dir", help="folder with default_llm.json (default: <data-dir>/llm_candidates)")
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results", "drift"))
    parser.add_argument("--stream-mode", choices=("blocks", "interleaved"), default="blocks")
    parser.add_argument("--run-name", default="drift")
    parser.add_argument("--routers", help="comma-separated subset of: " + ",".join(LEARNED_ROUTERS)
                        + "; 'none' runs only the references and the trackers")
    parser.add_argument("--seeds", type=int, help="number of seeds (0..n-1); default from config")
    parser.add_argument("--alpha", type=float, help="with --beta: run a single (alpha, beta)")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--label-rule", choices=LABEL_RULES, help="default from config")
    parser.add_argument("--window", type=int, help="queries per window; default from config")
    parser.add_argument("--recurrence", action="store_true", help="enable the recurrence phase")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", action="store_true", help="show the routers' own output")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["stream_mode"] = args.stream_mode
    if args.window:
        cfg["window"] = args.window
    if args.recurrence:
        for p in cfg["phases"]:
            if p.get("recurrence"):
                p["enabled"] = True
    data_dir = os.path.abspath(args.data_dir or os.path.join(HERE, cfg.get("data_dir", "data")))
    pool_dir = os.path.abspath(args.pool_dir or os.path.join(data_dir, "llm_candidates"))
    out_dir = os.path.abspath(args.out_dir)
    if (args.alpha is None) != (args.beta is None):
        parser.error("--alpha and --beta go together")
    weights = [[args.alpha, args.beta]] if args.alpha is not None else cfg["reward_weights"]
    routers = cfg["routers"] if not args.routers else (
        [] if args.routers == "none" else args.routers.split(","))
    seeds = list(range(args.seeds if args.seeds is not None else int(cfg.get("seeds", 5))))
    run(cfg, data_dir, pool_dir, out_dir, args.run_name, routers, seeds, weights,
        args.label_rule or cfg.get("label_rule", "cheapest"), args.device, args.verbose)


if __name__ == "__main__":
    main()
