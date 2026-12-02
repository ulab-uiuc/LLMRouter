#!/usr/bin/env python3
"""Regenerate a free-tier fallback model map from the OmniRoute free catalog.

Harness-agnostic companion to ``examples/hermes_handoff_check.py``: given a
*base* model map (slug -> primary model ID) and the current OmniRoute free
catalog, write a new map where every slug's value is a list
``[primary, fallback1, ...]`` so the handoff loop has candidates to try when
the primary is exhausted or fails.

Also emits (``--hermes-config``) a Hermes ``fallback_providers`` YAML block
pointing at a local OmniRoute endpoint (``base_url``), so the same free pool is
available to Hermes' native provider-fallback layer.

Usage:
    python examples/sync_omniroute_fallback.py \
        --base-map examples/base_model_map.json \
        [--out PATH] [--catalog URL]
    python examples/sync_omniroute_fallback.py --hermes-config PATH

Requires an internet connection (urllib stdlib only).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO = "cheaper-inference/OmniRoute"
DEFAULT_CATALOG_URL = (
    "https://raw.githubusercontent.com/"
    f"{REPO}/main/open-sse/config/freeModelCatalog.data.ts"
)
DEFAULT_BASE_MAP = Path(__file__).resolve().parent / "base_model_map.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "omniroute_free_fallback_map.json"

ENTRY_RE = re.compile(
    r"\{\s*provider\s*:\s*[\"'](?P<provider>[^\"']+)[\"']\s*,"
    r"\s*modelId\s*:\s*[\"'](?P<modelId>[^\"']+)[\"']\s*,"
    r"\s*displayName\s*:\s*[\"'](?P<displayName>[^\"']+)[\"']\s*,"
    r"\s*monthlyTokens\s*:\s*(?P<monthlyTokens>\d+)\s*,\s*creditTokens\s*:\s*\d+\s*,"
    r"\s*freeType\s*:\s*[\"'](?P<freeType>[^\"']+)[\"']",
)

# Most durable free tiers first, so a capped fallback chain keeps the models
# least likely to run out.  (Same order a human would put them in.)
FREETYPE_PRIORITY = {
    "recurring-uncapped": 0,
    "keyless": 1,
    "recurring-daily": 2,
    "recurring-monthly": 3,
    "recurring-credit": 4,
    "one-time-initial": 5,
}


def fetch_catalog(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def load_base_map(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read base map: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError("base map must be a JSON object")
    out: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("base map must be slug -> primary model ID (strings only)")
        out[key] = value
    if not out:
        raise ValueError("base map must not be empty")
    return out


def parse_free_models(content: str) -> list[str]:
    """Return ``provider/modelId`` strings for entries not marked discontinued.

    Output is ordered by free-tier durability (uncapped/keyless first) so that
    consumers which cap the fallback chain keep the models least likely to run
    out.
    """
    entries: list[tuple[str, str]] = []  # (freeType, provider/modelId)
    for match in ENTRY_RE.finditer(content):
        if match.group("freeType") == "discontinued":
            continue
        entries.append(
            (
                match.group("freeType"),
                f"{match.group('provider')}/{match.group('modelId')}",
            )
        )
    entries.sort(
        key=lambda item: (
            FREETYPE_PRIORITY.get(item[0], 99),
            item[1],
        )
    )
    return [model_id for _, model_id in entries]


def build_map(base: dict[str, str], free_models: list[str]) -> dict[str, list[str]]:
    return {slug: [primary, *free_models] for slug, primary in base.items()}


def build_hermes_config(
    free_models: list[str],
    base_url: str = "http://localhost:20128/v1",
    max_entries: int = 10,
) -> str:
    """Emit a Hermes ``fallback_providers`` YAML block for the free pool.

    Each entry is a ``custom`` OpenAI-compatible endpoint pointed at the local
    OmniRoute gateway, keyed to one free model.  The chain is capped at
    ``max_entries`` because Hermes walks it in order and the first working
    provider wins — the durable (uncapped/keyless first) ordering from
    ``parse_free_models`` is what makes the cap safe.
    """
    lines = ["fallback_providers:"]
    for model in free_models[:max_entries]:
        lines.append("  - provider: custom")
        lines.append(f"    model: {model}")
        lines.append(f"    base_url: {base_url}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-map", type=Path, default=DEFAULT_BASE_MAP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG_URL)
    parser.add_argument(
        "--hermes-config",
        type=Path,
        default=None,
        help="Also write a Hermes fallback_providers YAML block to this path",
    )
    parser.add_argument("--base-url", default="http://localhost:20128/v1")
    args = parser.parse_args(argv)

    try:
        content = fetch_catalog(args.catalog)
        base = load_base_map(args.base_map)
    except (OSError, ValueError) as exc:
        print(f"sync-omniroute-fallback: {exc}", file=sys.stderr)
        return 2

    free_models = parse_free_models(content)
    if not free_models:
        print("sync-omniroute-fallback: catalog produced no free models", file=sys.stderr)
        return 2

    mapping = build_map(base, free_models)
    args.out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report: dict[str, Any] = {
        "out": str(args.out),
        "free_models": len(free_models),
        "slugs": len(mapping),
    }
    if args.hermes_config is not None:
        args.hermes_config.write_text(
            build_hermes_config(free_models, base_url=args.base_url),
            encoding="utf-8",
        )
        report["hermes_config"] = str(args.hermes_config)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
