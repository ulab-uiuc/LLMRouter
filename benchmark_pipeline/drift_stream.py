"""Build the drift stream used by run_drift.py from the downloaded xRouteBench files.

Reads benchmark_pipeline/data/<scenario>/routing_data_{train,test}.jsonl and the
matching query_embeddings_{train,test}.pt (see download_data.py and
generate_embeddings.py). Two properties of those files shape this module:

* ``embedding_id`` restarts at 0 in every scenario and split, and
  llmrouter_generic/train has 4489 ids for 4487 query texts. A stream item is
  therefore keyed by (scenario, split, embedding_id), never by id or text
  alone, and its embedding is looked up in that scenario/split's tensor.
* Each (query, model) pair is one row, so rows are grouped per item to get the
  outcomes of all candidate models; every item must have exactly one row per
  model.

All items get one global integer id (row of ``Stream.embeddings``, ``perf`` and
``cost``) so that windows mixing scenarios can be handed to the routers with a
single embedding store.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from run_pipeline import composite_reward, load_pricing, reward_bounds, row_costs

EXCLUDED_SCENARIOS = {"personalized", "video"}
ROW_COLUMNS = ["query", "model_name", "performance", "input_tokens", "output_tokens", "embedding_id"]
LABEL_RULES = ("cheapest", "repo")


def item_key(scenario, split, embedding_id):
    return f"{scenario}|{split}|{int(embedding_id)}"


@dataclass
class Phase:
    name: str
    scenarios: list
    stream: np.ndarray   # global ids, unshuffled
    heldout: np.ndarray  # global ids of the phase's held-out evaluation set
    control: bool = False
    recurrence: bool = False


@dataclass
class Stream:
    models: list               # column order of perf / cost
    keys: list                 # global id -> (scenario|split|embedding_id)
    texts: list                # global id -> query text
    embeddings: torch.Tensor   # [n_items, dim], row = global id
    perf: np.ndarray           # [n_items, n_models] recorded performance
    cost: np.ndarray           # [n_items, n_models] price cost (row_costs)
    file_order: np.ndarray     # [n_items, n_models] model indices in source-file row order
    warm: np.ndarray           # global ids of the warm-start set
    phases: list
    leakage: dict
    stream_mode: str = "blocks"
    heldout_phases: list = None


def load_split(data_dir, scenario, split):
    """Routing rows and the embedding tensor of one scenario/split."""
    base = os.path.join(data_dir, scenario)
    rows_path = os.path.join(base, f"routing_data_{split}.jsonl")
    emb_path = os.path.join(base, f"query_embeddings_{split}.pt")
    for path in (rows_path, emb_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing. Run: python download_data.py && "
                "python generate_embeddings.py --device mps")
    rows = pd.read_json(rows_path, lines=True)
    for col in ("input_tokens", "output_tokens"):
        if col not in rows:
            rows[col] = 0
    rows = rows[ROW_COLUMNS].copy()
    emb = torch.load(emb_path, map_location="cpu")
    if not torch.is_tensor(emb):
        raise TypeError(f"{emb_path}: expected a tensor indexed by embedding_id")
    if len(emb) <= int(rows["embedding_id"].max()):
        raise ValueError(f"{emb_path}: {len(emb)} rows but embedding_id goes up to "
                         f"{int(rows['embedding_id'].max())}")
    return rows, emb


def _phase_specs(cfg):
    specs = [p for p in cfg["phases"] if p.get("enabled", True)]
    scenarios = {cfg["warm_start"]["scenario"]} | {s for p in specs for s in p["scenarios"]}
    excluded = sorted(scenarios & EXCLUDED_SCENARIOS)
    if excluded:
        raise ValueError(f"scenarios {excluded} are excluded from the drift stream")
    return specs


def build_stream(cfg, data_dir, pool_dir, log=print):
    """Load every needed scenario/split once and build the warm start, phases and held-out sets."""
    mode = cfg.get("stream_mode", "blocks")
    if mode not in ("blocks", "interleaved"):
        raise ValueError(f"unknown stream mode: {mode}")
    specs = _phase_specs(cfg)
    if mode == "interleaved" and any(p.get("recurrence") for p in specs):
        raise ValueError("interleaved mode does not support recurrence")
    pricing = load_pricing(pool_dir)
    warm_split = (cfg["warm_start"]["scenario"], cfg["warm_start"]["split"])
    needed = [warm_split]
    for p in specs:
        needed += [(s, p["split"]) for s in p["scenarios"]] + [(s, "test") for s in p["scenarios"]]
    needed = list(dict.fromkeys(needed))

    frames, tensors = [], {}
    for scenario, split in needed:
        rows, tensors[(scenario, split)] = load_split(data_dir, scenario, split)
        rows["scenario"], rows["split"] = scenario, split
        rows["key"] = scenario + "|" + split + "|" + rows["embedding_id"].astype(int).astype(str)
        frames.append(rows)
    rows = pd.concat(frames, ignore_index=True)

    unpriced = sorted(set(rows["model_name"]) - set(pricing))
    if unpriced:
        raise ValueError(f"models without a price in default_llm.json: {unpriced}")
    present = set(rows["model_name"])
    models = [m for m in pricing if m in present]
    model_index = {m: i for i, m in enumerate(models)}
    rows["cost"] = row_costs(rows, pricing).astype(float)

    keys = pd.unique(rows["key"]).tolist()
    rows["gid"] = rows["key"].map({k: i for i, k in enumerate(keys)})
    per_item = rows.groupby("gid")["model_name"].agg(["size", "nunique"])
    bad = per_item[(per_item["size"] != len(models)) | (per_item["nunique"] != len(models))]
    if len(bad):
        raise ValueError(f"{len(bad)} items do not have exactly one row per model "
                         f"({len(models)} models), e.g. {keys[bad.index[0]]}")

    def matrix(col):
        return (rows.pivot(index="gid", columns="model_name", values=col)
                .reindex(columns=models).to_numpy(dtype=float))

    perf, cost = matrix("performance"), matrix("cost")
    if np.isnan(perf).any():
        raise ValueError("missing performance values")

    file_order = np.empty((len(keys), len(models)), dtype=int)
    file_order[rows["gid"].to_numpy(), rows.groupby("gid").cumcount().to_numpy()] = \
        rows["model_name"].map(model_index).to_numpy()

    firsts = rows.drop_duplicates("gid").sort_values("gid")
    dim = next(iter(tensors.values())).shape[1]
    embeddings = torch.zeros(len(keys), dim)
    ids_of = {}
    for (scenario, split), grp in firsts.groupby(["scenario", "split"], sort=False):
        gids = torch.as_tensor(grp["gid"].to_numpy().copy())
        ids = torch.as_tensor(grp["embedding_id"].to_numpy().copy())
        embeddings[gids] = tensors[(scenario, split)][ids].float()
        ids_of[(scenario, split)] = gids.numpy()
    texts = firsts["query"].astype(str).tolist()

    rng = np.random.default_rng(cfg.get("split_seed", 0))
    warm = ids_of[warm_split]
    phase_streams = []
    for p in specs:
        pool = np.concatenate([ids_of[(s, p["split"])] for s in p["scenarios"]])
        if p.get("sample"):
            if p["sample"] > len(pool):
                raise ValueError(f"{p['name']}: sample {p['sample']} > {len(pool)} items")
            pool = np.sort(rng.choice(pool, p["sample"], replace=False))
        phase_streams.append(pool)
    all_stream = np.unique(np.concatenate(phase_streams))

    phases = []
    for p, pool in zip(specs, phase_streams):
        test = np.concatenate([ids_of[(s, "test")] for s in p["scenarios"]])
        heldout = np.setdiff1d(test, np.union1d(all_stream, warm))
        if not len(heldout):
            raise ValueError(f"{p['name']}: empty held-out set")
        phases.append(Phase(p["name"], list(p["scenarios"]), pool, heldout,
                            bool(p.get("control")), bool(p.get("recurrence"))))

    stream = Stream(models, keys, texts, embeddings, perf, cost, file_order, warm, phases, {})
    stream.leakage = check_leakage(stream, log)
    if mode == "interleaved":
        stream.stream_mode = mode
        stream.heldout_phases = phases
        stream.phases = [Phase("MIX", list(dict.fromkeys(s for p in phases for s in p.scenarios)),
                               np.concatenate(phase_streams),
                               np.unique(np.concatenate([p.heldout for p in phases])))]
        if len(stream.phases[0].stream) != len(set(stream.phases[0].stream)):
            raise AssertionError("duplicate stream keys")
        stream.leakage = check_leakage(stream, log)
    return stream


def check_leakage(stream, log=print):
    """Assert no query-text overlap between warm start, stream phases and held-out sets.

    A recurrence phase replays warm-start queries on purpose; only its overlap
    with the warm start is exempt (and still counted).
    """
    texts = np.asarray(stream.texts, dtype=object)
    warm = set(texts[stream.warm])
    heldout_ids = np.unique(np.concatenate([p.heldout for p in stream.phases]))
    heldout = set(texts[heldout_ids])
    counts, exempt = {"warm&heldout": len(warm & heldout)}, set()
    phase_texts = [(p, set(texts[p.stream])) for p in stream.phases]
    for i, (p, t) in enumerate(phase_texts):
        counts[f"warm&{p.name}"] = len(warm & t)
        if p.recurrence:
            exempt.add(f"warm&{p.name}")
        counts[f"{p.name}&heldout"] = len(t & heldout)
        for q, u in phase_texts[i + 1:]:
            counts[f"{p.name}&{q.name}"] = len(t & u)
    # Key-level check as well: held-out items never enter the stream or warm start
    counts["heldout&stream_or_warm_ids"] = len(np.intersect1d(
        heldout_ids, np.concatenate([stream.warm] + [p.stream for p in stream.phases])))
    log("[leakage] query-text overlaps: " + ", ".join(f"{k}={v}" for k, v in counts.items())
        + (f" (exempt by design: {sorted(exempt)})" if exempt else ""))
    violations = {k: v for k, v in counts.items() if v and k not in exempt}
    if violations:
        raise AssertionError(f"leakage between warm start, stream and held-out sets: {violations}")
    return counts


def stream_windows(stream, seed, window):
    """[(phase index, global ids)] in arrival order: seeded shuffle within each phase,
    windows of ``window`` queries that never cross a phase boundary."""
    rng = np.random.default_rng(seed)
    out = []
    for pi, phase in enumerate(stream.phases):
        order = rng.permutation(phase.stream)
        out += [(pi, order[i:i + window]) for i in range(0, len(order), window)]
    return out


def reward_matrix(stream, alpha, beta):
    """Reward of every (item, model); the normalisers come from the warm-start rows only."""
    bounds = reward_bounds(stream.perf[stream.warm].ravel(), stream.cost[stream.warm].ravel())
    return composite_reward(stream.perf, stream.cost, alpha, beta, bounds), bounds


def _cheapest_first(stream, reward, gids, order):
    r = np.take_along_axis(reward[gids], order, axis=1)
    c = np.take_along_axis(stream.cost[gids], order, axis=1)
    return np.take_along_axis(order, np.lexsort((c, -r), axis=-1), axis=1)


def label_choice(stream, reward, gids):
    """Per item, the cheapest model among the maximum-reward models."""
    gids = np.asarray(gids)
    return _cheapest_first(stream, reward, gids, stream.file_order[gids])[:, 0]


def training_rows(stream, reward, gids, label_rule="cheapest"):
    """Rows in the routing_data_train schema for ``gids``, with performance = reward.

    ``query`` is the item key, so items sharing a text stay separate when the
    trainers group by query, and ``embedding_id`` is the global id. With
    ``cheapest`` the rows of each item are ordered by reward descending then cost
    ascending, so the repo's groupby-idxmax (first maximum) labels the item with
    the cheapest maximum-reward model; ``repo`` keeps the source-file order.
    """
    if label_rule not in LABEL_RULES:
        raise ValueError(f"label_rule must be one of {LABEL_RULES}")
    gids = np.asarray(gids)
    order = stream.file_order[gids]
    if label_rule == "cheapest":
        order = _cheapest_first(stream, reward, gids, order)
    g = np.repeat(gids, len(stream.models))
    m = order.ravel()
    return pd.DataFrame({
        "query": np.asarray(stream.keys, dtype=object)[g],
        "model_name": np.asarray(stream.models, dtype=object)[m],
        "performance": reward[g, m],
        "embedding_id": g,
    })
