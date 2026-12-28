"""Drift-stream construction and the prequential runner, on a tiny synthetic benchmark.

The fake folder mirrors the real layout (data/<scenario>/routing_data_{split}.jsonl
plus query_embeddings_{split}.pt, prices in llm_candidates/default_llm.json) and
its traps: embedding_id restarts at 0 in every scenario and split, and the warm
start has one query text under two embedding ids.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmark_pipeline"))

import drift_stream  # noqa: E402
import run_drift  # noqa: E402
from drift_stream import build_stream, label_choice, reward_matrix, stream_windows, training_rows  # noqa: E402
from llmrouter.models.base_trainer import BaseTrainer  # noqa: E402

DIM = 8
# name: (size, input price, output price); pool order is not the order in the files
POOL = {"m_big": ("70B", 0.9, 0.9), "m_small": ("1B", 0.05, 0.05),
        "m_mid": ("7B", 0.2, 0.2), "m_alt": ("13B", 0.4, 0.4)}
FILE_ORDER = ["m_big", "m_alt", "m_mid", "m_small"]
# best model per scenario; ties on m_big/m_small for every 5th item
BEST = {"llmrouter_generic": "m_mid", "scen_a": "m_big", "scen_b": "m_alt"}
SIZES = {("llmrouter_generic", "train"): 40, ("llmrouter_generic", "test"): 30,
         ("scen_a", "train"): 25, ("scen_a", "test"): 10,
         ("scen_b", "train"): 25, ("scen_b", "test"): 10}
AXIS = {"llmrouter_generic": 0, "scen_a": 1, "scen_b": 2}

CONFIG = {
    "split_seed": 0,
    "warm_start": {"scenario": "llmrouter_generic", "split": "train"},
    "phases": [
        {"name": "P0_control", "scenarios": ["llmrouter_generic"], "split": "test",
         "sample": 10, "control": True},
        {"name": "P1_a", "scenarios": ["scen_a"], "split": "train"},
        {"name": "P2_b", "scenarios": ["scen_b"], "split": "train"},
        {"name": "P4_recurrence", "scenarios": ["llmrouter_generic"], "split": "train",
         "sample": 8, "recurrence": True, "enabled": False},
    ],
    "window": 10, "reward_weights": [[1.0, 0.0], [0.8, 0.2]], "label_rule": "cheapest",
    "retrain_every": [1, 2], "slide_size": 30, "delay_fraction": 0.9, "bootstrap": 200,
    "routers": ["knnrouter", "mlprouter", "elorouter"],
    "strategies": {
        "knnrouter": ["static", "retrain_all", "retrain_slide", "incremental"],
        "mlprouter": ["static", "retrain_all", "incremental"],
        "elorouter": ["static", "retrain_all", "incremental"],
        "mfrouter": ["static", "incremental"],
        "svmrouter": ["static", "retrain_all"],
    },
    "hparams": {
        "knnrouter": {"n_neighbors": 3, "n_jobs": 1},
        "mlprouter": {"hidden_layer_sizes": [16], "epochs": 20, "batch_size": 16,
                      "online_epochs": 5},
        "mfrouter": {"latent_dim": 8, "epochs": 10, "batch_size": 16, "online_epochs": 2},
        "svmrouter": {"probability": False},
    },
}

RUN_KEYS = {"strategy", "router", "seed", "warm_fit_seconds", "windows", "stream", "heldout",
            "heldout_trace", "adaptation_delay", "forgetting", "update_seconds"}
WINDOW_KEYS = {"window", "phase", "n", "perf", "cost", "reward", "reward_sum", "update_seconds",
               "regret_best_fixed", "regret_oracle", "regret_retrain_all"}
STREAM_KEYS = {"mean_perf", "mean_cost", "mean_reward", "cum_regret_best_fixed",
               "cum_regret_oracle", "cum_regret_retrain_all"}
FORGETTING_KEYS = {"set", "start", "after_control", "end", "change_vs_start", "change_vs_control"}
DELAY_KEYS = {"static", "indomain", "target", "queries", "windows", "status"}
REPORT_KEYS = {"config", "data", "references", "indomain_heldout_reward", "runs", "summary"}
SUMMARY_KEYS = {"n_seeds", "mean_reward", "mean_perf", "mean_cost", "cum_regret_best_fixed",
                "cum_regret_oracle", "cum_regret_retrain_all", "update_seconds_mean", "heldout",
                "forgetting_change_vs_start", "forgetting_change_vs_control"}


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _text(scenario, split, i):
    if (scenario, split) == ("llmrouter_generic", "train") and i == 1:
        return "llmrouter_generic-train-q0"  # same text as id 0: two ids, one query
    return f"{scenario}-{split}-q{i}"


def make_benchmark(root, overrides=None):
    """Write the fake benchmark under ``root``; ``overrides`` maps (scenario, split, id) to a text."""
    rng = np.random.default_rng(0)
    data = root / "data"
    pool = data / "llm_candidates"
    pool.mkdir(parents=True)
    (pool / "default_llm.json").write_text(json.dumps(
        {m: {"size": s, "input_price": ip, "output_price": op, "model": m}
         for m, (s, ip, op) in POOL.items()}))
    for (scenario, split), n in SIZES.items():
        folder = data / scenario
        folder.mkdir(exist_ok=True)
        vectors = rng.normal(0.0, 0.05, size=(n, DIM))
        vectors[:, AXIS[scenario]] += 1.0
        torch.save(torch.tensor(vectors, dtype=torch.float32), folder / f"query_embeddings_{split}.pt")
        rows = []
        for i in range(n):  # embedding_id restarts at 0 in every file
            text = (overrides or {}).get((scenario, split, i), _text(scenario, split, i))
            for m in FILE_ORDER:
                if i % 5 == 0:
                    perf = 1.0 if m in ("m_big", "m_small") else 0.0
                else:
                    perf = 0.9 if m == BEST[scenario] else 0.2
                rows.append({"query": text, "model_name": m, "performance": perf,
                             "input_tokens": 100,
                             "output_tokens": 50 + 10 * i + (1000 if scenario == "scen_b" else 0),
                             "embedding_id": i, "response": "x"})
        (folder / f"routing_data_{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return data, pool


@pytest.fixture
def bench(tmp_path):
    return make_benchmark(tmp_path)


def _build(data, pool, cfg=CONFIG, log=None):
    return build_stream(cfg, str(data), str(pool), log=log or (lambda *_: None))


def test_items_keyed_by_scenario_split_id(bench):
    data, pool = bench
    stream = _build(data, pool)
    assert len(stream.keys) == len(set(stream.keys)) == sum(SIZES.values())
    # the duplicated warm-start text stays two items
    dup = [k for k, t in zip(stream.keys, stream.texts) if t == "llmrouter_generic-train-q0"]
    assert dup == ["llmrouter_generic|train|0", "llmrouter_generic|train|1"]
    # embedding_id 3 exists in every file; each item gets its own file's vector
    for scenario, split in SIZES:
        g = stream.keys.index(f"{scenario}|{split}|3")
        source = torch.load(data / scenario / f"query_embeddings_{split}.pt")[3]
        assert torch.equal(stream.embeddings[g], source)
    a = stream.keys.index("scen_a|train|3")
    b = stream.keys.index("scen_b|train|3")
    assert not torch.equal(stream.embeddings[a], stream.embeddings[b])
    # all-model outcomes per item, in the stream's model order
    assert stream.perf.shape == (len(stream.keys), len(POOL))
    assert stream.perf[a, stream.models.index("m_big")] == 0.9
    assert stream.perf[b, stream.models.index("m_alt")] == 0.9


def test_item_missing_a_model_row_raises(bench):
    data, pool = bench
    path = data / "scen_a" / "routing_data_train.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]))
    with pytest.raises(ValueError, match="exactly one row per model"):
        _build(data, pool)


def test_no_leakage_between_warm_stream_heldout(bench):
    data, pool = bench
    logs = []
    stream = _build(data, pool, log=logs.append)
    warm = set(stream.warm)
    streamed = [set(p.stream) for p in stream.phases]
    heldout = set().union(*(set(p.heldout) for p in stream.phases))
    assert not warm & heldout
    for s in streamed:
        assert not s & warm and not s & heldout
    texts = np.asarray(stream.texts, dtype=object)
    assert not set(texts[list(warm)]) & set(texts[list(heldout)])
    p0 = stream.phases[0]
    assert len(p0.stream) == 10 and len(p0.heldout) == 20  # rest of generic/test
    assert all(v == 0 for v in stream.leakage.values())
    assert any(line.startswith("[leakage]") for line in logs)


def test_text_overlap_raises(tmp_path):
    # a scen_a test query that repeats a warm-start text, under a different id
    data, pool = make_benchmark(tmp_path, {("scen_a", "test", 4): "llmrouter_generic-train-q7"})
    with pytest.raises(AssertionError, match="warm&heldout"):
        _build(data, pool)


def test_recurrence_is_the_only_exempt_overlap(bench):
    data, pool = bench
    cfg = json.loads(json.dumps(CONFIG))
    cfg["phases"][-1]["enabled"] = True
    logs = []
    stream = _build(data, pool, cfg, log=logs.append)
    assert stream.leakage["warm&P4_recurrence"] == 8
    assert "exempt by design" in logs[0]
    assert np.array_equal(stream.phases[-1].heldout, stream.phases[0].heldout)


def test_excluded_scenarios_raise(bench):
    data, pool = bench
    cfg = json.loads(json.dumps(CONFIG))
    cfg["phases"][1]["scenarios"] = ["video"]
    with pytest.raises(ValueError, match="excluded"):
        _build(data, pool, cfg)


def test_windows_stay_inside_phases(bench):
    data, pool = bench
    stream = _build(data, pool)
    windows = stream_windows(stream, seed=3, window=10)
    assert [len(g) for _, g in windows] == [10, 10, 10, 5, 10, 10, 5]
    for pi, g in windows:
        assert set(g) <= set(stream.phases[pi].stream)
    assert [list(g) for _, g in windows] == [list(g) for _, g in stream_windows(stream, 3, 10)]


def test_label_rule_picks_cheapest_of_tied_maxima(bench):
    data, pool = bench
    stream = _build(data, pool)
    reward, _ = reward_matrix(stream, 1.0, 0.0)
    tied = [g for g, k in enumerate(stream.keys) if k.endswith("|0") or k.endswith("|5")]
    best = BaseTrainer._best_rows(training_rows(stream, reward, tied, "cheapest"))
    assert set(best["model_name"]) == {"m_small"}
    # the repo rule keeps file order: m_big is listed first among the tied maxima
    best = BaseTrainer._best_rows(training_rows(stream, reward, tied, "repo"))
    assert set(best["model_name"]) == {"m_big"}
    assert {stream.models[i] for i in label_choice(stream, reward, tied)} == {"m_small"}


def test_normalisers_come_from_warm_start(bench):
    data, pool = bench
    stream = _build(data, pool)
    _, bounds = reward_matrix(stream, 0.8, 0.2)
    w = stream.warm
    assert bounds == (stream.perf[w].min(), stream.perf[w].max(),
                      stream.cost[w].min(), stream.cost[w].max())
    # stream costs above the warm-start maximum are not clipped
    assert stream.cost.max() > bounds[3]
    reward, _ = reward_matrix(stream, 0.0, 1.0)
    assert reward.min() < -1.0


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """One end-to-end CLI run: kNN, MLP and Elo, 1 seed, two (alpha, beta) pairs."""
    root = tmp_path_factory.mktemp("bench")
    data, pool = make_benchmark(root)
    cfg_path = root / "drift.yaml"
    cfg_path.write_text(yaml.safe_dump(CONFIG))
    calls = []
    real = drift_stream.reward_bounds
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(drift_stream, "reward_bounds", lambda *a: calls.append(a) or real(*a))
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        run_drift.main(["--config", str(cfg_path), "--data-dir", str(data),
                        "--out-dir", str(root / "out"), "--run-name", "smoke", "--seeds", "1"])
        torch.set_num_threads(old)
    reports = [json.loads((root / "out" / f"smoke_a{a}_b{b}.json").read_text())
               for a, b in CONFIG["reward_weights"]]
    return {"reports": reports, "calls": calls, "root": root}


def test_smoke_end_to_end(smoke):
    csv = pd.read_csv(smoke["root"] / "out" / "smoke_summary.csv")
    assert len(csv) == 2 * len(smoke["reports"][0]["summary"])
    expected = {"ref:oracle", "ref:best_fixed_phase", "ref:largest_llm", "ref:smallest_llm",
                "knnrouter:static", "knnrouter:retrain_all_R1", "knnrouter:retrain_all_R2",
                "knnrouter:retrain_slide_R1", "knnrouter:retrain_slide_R2",
                "knnrouter:incremental", "mlprouter:static", "mlprouter:retrain_all_R1",
                "mlprouter:retrain_all_R2", "mlprouter:incremental", "elorouter:static",
                "elorouter:retrain_all_R1", "elorouter:retrain_all_R2", "elorouter:incremental",
                "tracker:static", "tracker:retrain_all", "tracker:g0.5", "tracker:g0.8",
                "tracker:g0.95"}
    for report in smoke["reports"]:
        assert set(report["summary"]) == expected
        assert report["references"]["largest_llm"] == "m_big"
        assert report["references"]["smallest_llm"] == "m_small"
        assert report["references"]["best_fixed_per_phase"] == {
            "P0_control": "m_mid", "P1_a": "m_big", "P2_b": "m_alt"}
    # incremental kNN adapts to the new phases, the static router does not
    s = smoke["reports"][0]["summary"]
    assert (s["knnrouter:incremental"]["heldout"]["P2_b"]["P2_b"]["mean"]
            > s["knnrouter:static"]["heldout"]["P2_b"]["P2_b"]["mean"])


def test_normalisers_computed_once_per_weight_pair(smoke):
    assert len(smoke["calls"]) == len(CONFIG["reward_weights"])
    n_warm_rows = SIZES[("llmrouter_generic", "train")] * len(POOL)
    assert all(len(perf) == len(cost) == n_warm_rows for perf, cost in smoke["calls"])
    for report in smoke["reports"]:
        assert len(report["data"]["reward_bounds"]) == 4


def test_metrics_have_all_expected_keys(smoke):
    for report in smoke["reports"]:
        assert set(report) == REPORT_KEYS
        for run in report["runs"]:
            assert set(run) == RUN_KEYS
            assert set(run["stream"]) == STREAM_KEYS
            assert set(run["forgetting"]) == FORGETTING_KEYS
            assert set(run["heldout"]) == {"start", "P0_control", "P1_a", "P2_b"}
            assert len(run["windows"]) == 7
            for w in run["windows"]:
                assert set(w) == WINDOW_KEYS
            if run["router"] is not None:
                for d in run["adaptation_delay"].values():
                    assert set(d) == DELAY_KEYS
                    assert d["status"] in ("reached", "not reached", "no gap")
        for name, s in report["summary"].items():
            assert SUMMARY_KEYS <= set(s)
            assert s["mean_reward"]["ci95_seeds"][0] == s["mean_reward"]["ci95_seeds"][1]  # 1 seed
            if not name.startswith("ref:"):
                assert "adaptation_delay" in s
            if ":retrain" in name or ":static" in name or ":incremental" in name:
                assert s["cum_regret_retrain_all"]["mean"] is not None


def test_cumulative_regret_and_oracle(smoke):
    for report in smoke["reports"]:
        for run in report["runs"]:
            curve = [w["regret_oracle"] for w in run["windows"]]
            assert all(b >= a - 1e-9 for a, b in zip(curve, curve[1:]))
            assert curve[0] >= 0
            if run["strategy"] == "ref:oracle":
                assert curve[-1] == pytest.approx(0.0)
                assert run["stream"]["cum_regret_oracle"] == pytest.approx(0.0)
            if run["strategy"].endswith(":retrain_all_R1"):
                assert run["stream"]["cum_regret_retrain_all"] == pytest.approx(0.0)


def test_mf_and_svm_run_end_to_end(tmp_path):
    # MF has no retrain_all baseline, so its regret against it stays empty
    data, _ = make_benchmark(tmp_path)
    cfg_path = tmp_path / "drift.yaml"
    cfg_path.write_text(yaml.safe_dump(CONFIG))
    run_drift.main(["--config", str(cfg_path), "--data-dir", str(data), "--out-dir",
                    str(tmp_path / "out"), "--run-name", "mfsvm", "--seeds", "1",
                    "--routers", "mfrouter,svmrouter", "--alpha", "1", "--beta", "0"])
    report = json.loads((tmp_path / "out" / "mfsvm_a1.0_b0.0.json").read_text())
    s = report["summary"]
    assert {"mfrouter:static", "mfrouter:incremental", "svmrouter:static",
            "svmrouter:retrain_all_R1", "svmrouter:retrain_all_R2"} <= set(s)
    assert s["mfrouter:incremental"]["cum_regret_retrain_all"]["mean"] is None
    assert s["svmrouter:retrain_all_R1"]["cum_regret_retrain_all"]["mean"] == pytest.approx(0.0)
    csv = pd.read_csv(tmp_path / "out" / "mfsvm_summary.csv")
    assert set(csv["strategy"]) == set(s)


def test_tracker_follows_the_new_best_model(bench):
    data, pool = bench
    stream = _build(data, pool)
    reward, _ = reward_matrix(stream, 1.0, 0.0)
    ctx = run_drift.Context(stream, reward, 1.0, 0.0, "cheapest", {}, "", "", "")
    windows = stream_windows(stream, seed=0, window=10)
    trackers = run_drift.tracker_policies(ctx, [0.5])
    picks = {}
    for name, policy in trackers.items():
        policy.start(stream.warm)
        picks[name] = []
        for w, (pi, g) in enumerate(windows, 1):
            picks[name].append((pi, stream.models[policy.predict(g)[0]]))
            policy.reveal(g, None, w)
    # warm start and P0: m_mid is best; P1: m_big; P2: m_alt
    assert {m for _, m in picks["tracker:static"]} == {"m_mid"}
    fast = picks["tracker:g0.5"]
    for pi, best in ((1, "m_big"), (2, "m_alt")):
        phase = [m for p, m in fast if p == pi]
        assert phase[0] != best      # still on the previous phase's model at the boundary
        switch = phase.index(best)
        assert 1 <= switch <= 2 and phase[switch:] == [best] * (len(phase) - switch)



def test_interleaved_union_and_windows(bench):
    data, pool = bench
    blocks = _build(data, pool)
    mixed = _build(data, pool, {**CONFIG, "stream_mode": "interleaved"})
    assert [p.name for p in mixed.phases] == ["MIX"]
    ids = mixed.phases[0].stream
    assert len(ids) == len(set(ids))
    assert set(ids) == set(np.concatenate([p.stream for p in blocks.phases]))
    assert all(v == 0 for v in mixed.leakage.values())
    for a, b in zip(blocks.phases, mixed.heldout_phases):
        np.testing.assert_array_equal(a.heldout, b.heldout)
    windows = stream_windows(mixed, 3, 10)
    assert any(len({mixed.keys[i].split("|")[0] for i in g}) > 1 for _, g in windows)
    assert [list(g) for _, g in windows] == [list(g) for _, g in stream_windows(mixed, 3, 10)]
    assert [list(g) for _, g in windows] != [list(g) for _, g in stream_windows(mixed, 4, 10)]


def test_interleaved_query_aware_router(tmp_path):
    data, pool = make_benchmark(tmp_path)
    cfg = {**CONFIG, "stream_mode": "interleaved", "phases": CONFIG["phases"][1:3]}
    stream = _build(data, pool, cfg)
    assert len({stream.keys[i].split("|")[0] for i in stream.phases[0].stream}) == 2
    # Two separable domains with opposing winners, including warm-start examples.
    domains = np.asarray([1 if k.startswith("scen_b|") else 0 for k in stream.keys])
    domains[stream.warm[1::2]] = 1
    stream.embeddings.zero_()
    stream.embeddings[torch.arange(len(domains)), torch.tensor(domains)] = 1
    stream.perf = np.zeros_like(stream.perf)
    stream.perf[np.arange(len(domains)), domains] = 1
    work = tmp_path / "work"
    work.mkdir()
    emb = work / "emb.pt"
    torch.save(stream.embeddings, emb)
    report = run_drift.run_weights(cfg, stream, 1, 0, ["knnrouter"], [0], "cheapest",
                                   str(work), str(emb), str(pool / "default_llm.json"),
                                   "cpu", False, log=lambda *_: None)
    s = report["summary"]
    tracker = max(v["mean_reward"]["mean"] for k, v in s.items() if k.startswith("tracker:"))
    assert s["knnrouter:incremental"]["mean_reward"]["mean"] > tracker + 0.2
    assert abs(s["tracker:g0.5"]["mean_reward"]["mean"] - s["ref:best_fixed"]["mean_reward"]["mean"]) < 0.2
    assert s["ref:best_fixed_domain"]["mean_reward"]["mean"] >= s["ref:best_fixed"]["mean_reward"]["mean"]
    assert "adaptation_delay" not in s["knnrouter:incremental"]
    for run in report["runs"]:
        assert "adaptation_delay" not in run
        assert set(run["heldout"]["MIX"]) == {p.name for p in stream.heldout_phases}
        assert run["stream"]["cum_regret_best_fixed_domain"] == pytest.approx(
            run["windows"][-1]["regret_best_fixed_domain"])
    assert "cum_regret_best_fixed_domain" in run_drift.summary_rows(report)[0]


def test_interleaved_checkpoints(tmp_path):
    data, pool = make_benchmark(tmp_path)
    cfg = {**CONFIG, "stream_mode": "interleaved", "window": 2}
    reports = run_drift.run(cfg, str(data), str(pool), str(tmp_path / "out"), "mix",
                            [], [0], [[1, 0]], "cheapest", log=lambda *_: None)
    report = reports[0]
    assert report["config"]["stream_mode"] == "interleaved"
    assert (tmp_path / "out" / "mix_interleaved_a1.0_b0.0.json").exists()
    for run in report["runs"]:
        assert set(run["heldout"]) == {"start", "window_10", "window_20", "MIX"}
        assert len(run["windows"]) == 30
        assert {w["phase"] for w in run["windows"]} == {"MIX"}


@pytest.fixture
def tied_reward_context():
    from types import SimpleNamespace
    # Each domain has a reliable specialist and 17 intermittent alternatives.
    # On 95% of queries every model ties; cheap winner labels hide the specialist.
    domains = np.repeat([0, 1], 20)
    embeddings = torch.eye(2)[torch.tensor(domains)]
    rewards = np.ones((40, 18))
    rewards[19, 1:] = 0
    rewards[39, :] = 0
    rewards[39, 1] = 1
    cost = np.tile(np.arange(18, dtype=float), (40, 1))
    cost[:, 0] = 2
    cost[:, 2] = 0
    stream = SimpleNamespace(models=[f"m{i}" for i in range(18)],
                             embeddings=embeddings, cost=cost, warm=np.arange(40))
    return run_drift.Context(stream, rewards, 1, 0, "cheapest",
                             {"knnrouter": {"n_neighbors": 20}}, "", "", "")


def test_knnreg_domain_specialists_with_tied_winners(tied_reward_context):
    ctx = tied_reward_context
    policy = run_drift.KNNRewardPolicy(ctx)
    policy.start(ctx.stream.warm)
    np.testing.assert_array_equal(policy.predict([0, 20]), [0, 1])
    assert np.mean((ctx.reward == ctx.reward.max(axis=1, keepdims=True)).sum(axis=1) > 1) == 0.95
    # If predictions tie, use the lower warm-start mean cost.
    ctx.reward[:] = 1
    np.testing.assert_array_equal(policy.predict([0, 20]), [2, 2])


def test_knnreg_incremental_equals_retrain_all(tied_reward_context):
    ctx = tied_reward_context
    inc = run_drift.make_policy(ctx, "knnreg", "incremental", "inc", 0)
    ref = run_drift.make_policy(ctx, "knnreg", "retrain_all_R1", "ref", 0)
    warm = np.r_[np.arange(10), np.arange(20, 30)]
    for policy in (inc, ref):
        policy.start(warm)
    seen = list(warm)
    for w, window in enumerate((np.arange(10, 20), np.arange(30, 40)), 1):
        np.testing.assert_array_equal(inc.predict(np.arange(40)), ref.predict(np.arange(40)))
        seen.extend(window)
        for policy in (inc, ref):
            policy.reveal(window, seen, w)
        np.testing.assert_array_equal(inc.gids, ref.gids)
        np.testing.assert_array_equal(inc.predict(np.arange(40)), ref.predict(np.arange(40)))


def test_knnreg_beats_winner_label_knn_with_heavy_ties(tied_reward_context):
    from sklearn.neighbors import KNeighborsClassifier
    ctx = tied_reward_context
    tied = ctx.reward == ctx.reward.max(axis=1, keepdims=True)
    labels = np.where(tied, ctx.stream.cost, np.inf).argmin(axis=1)
    classifier = KNeighborsClassifier(n_neighbors=20, metric="cosine", n_jobs=1)
    classifier.fit(ctx.stream.embeddings.numpy(), labels)
    policy = run_drift.KNNRewardPolicy(ctx)
    policy.start(ctx.stream.warm)
    # Independent evaluation queries share domain embeddings with memory.
    choices = policy.predict(np.arange(40))
    winners = classifier.predict(ctx.stream.embeddings.numpy())
    evaluation = ctx.reward.copy()
    assert evaluation[np.arange(40), choices].mean() == 1
    assert evaluation[np.arange(40), winners].mean() == pytest.approx(0.95)


@pytest.mark.parametrize("explicit_pool", [False, True])
def test_cli_relative_directories_train_router(tmp_path, monkeypatch, explicit_pool):
    make_benchmark(tmp_path)
    cfg_path = tmp_path / "drift.yaml"
    cfg_path.write_text(yaml.safe_dump(CONFIG))
    monkeypatch.chdir(tmp_path)
    args = ["--config", "drift.yaml", "--data-dir", "data", "--out-dir", "out",
            "--routers", "knnrouter", "--seeds", "1", "--alpha", "1", "--beta", "0"]
    if explicit_pool:
        args += ["--pool-dir", "data/llm_candidates"]
    run_drift.main(args)
    report = json.loads((tmp_path / "out" / "drift_a1.0_b0.0.json").read_text())
    assert "knnrouter:incremental" in report["summary"]


@pytest.mark.parametrize("strategy", ["retrain_slide", "retrain_slide_R1", "unknown"])
def test_knnreg_rejects_unsupported_strategy(strategy):
    with pytest.raises(ValueError, match="knnreg does not support strategy"):
        run_drift.make_policy(None, "knnreg", strategy, "invalid", 30)
