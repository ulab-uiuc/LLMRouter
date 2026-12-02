#!/usr/bin/env python3
"""Regenerate the AdaL wrapper fallback model map from the OmniRoute free catalog.

The wrapper harness (``examples/adal_route_wrapper.py``) maps each router
model_slug to a *primary* model ID plus a *fallback* list.  This script pulls
the current free-model catalog from the OmniRoute GitHub repo and rewrites
``examples/adal_model_map_with_omniroute_fallback.json`` so the fallback pool
stays in sync with what is actually free.  Entries marked ``discontinued`` in
the catalog are excluded.

Optionally (``--hermes-config``) it also emits a Hermes ``fallback_providers``
YAML snippet pointing at the local OmniRoute endpoint (``base_url:
http://localhost:20128/v1``), so the same free pool is available to Hermes'
native provider-fallback layer — the wrapper map and the native chain stay in
lockstep.

Usage:
    python examples/sync_omniroute_fallback.py [--out PATH] [--catalog URL]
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

REPO = "cheaper-inference/OmniRoute"
DEFAULT_CATALOG_URL = (
    "https://raw.githubusercontent.com/"
    f"{REPO}/main/open-sse/config/freeModelCatalog.data.ts"
)
DEFAULT_OUT = Path(__file__).resolve().parent / "omniroute_free_fallback_map.json"

# Base slugs and their primary (paid/subscription) model ID.  The fallback
# candidates are appended after the primary for each slug.
PRIMARY_MODELS = {
    "__baseline__": "upstage/solar-mini4:free",
    "openai-gpt-6-luna": "upstage/solar-mini4:free",
    "zai-glm-5.3-flash": "upstage/solar-mini4:free",
    "anthropic-claude-sonnet-5-5": "upstage/solar-mini4:free",
    "anthropic-claude-opus-5-5": "upstage/solar-mini4:free",
}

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


def build_map(free_models: list[str]) -> dict[str, list[str]]:
    return {slug: [primary, *free_models] for slug, primary in PRIMARY_MODELS.items()}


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
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG_URL)
    parser.add_argument(
        "--hermes-config",
        type=Path,
        default=None,
        help="Also write a Hermes fallback_providers YAML block to this path",
    )
    args = parser.parse_args(argv)

    try:
        content = fetch_catalog(args.catalog)
    except OSError as exc:
        print(f"sync-omniroute-fallback: cannot fetch catalog: {exc}", file=sys.stderr)
        return 2

    free_models = parse_free_models(content)
    if not free_models:
        print("sync-omniroute-fallback: catalog produced no free models", file=sys.stderr)
        return 2

    mapping = build_map(free_models)
    args.out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = {"out": str(args.out), "free_models": len(free_models), "slugs": len(mapping)}
    if args.hermes_config is not None:
        args.hermes_config.write_text(build_hermes_config(free_models), encoding="utf-8")
        report["hermes_config"] = str(args.hermes_config)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
