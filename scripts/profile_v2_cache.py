#!/usr/bin/env python3
"""CPU-only bounded cache and pack revalidation profile on admitted records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.crs_pointercad.training import PreparedStage2Corpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--provisional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.provisional / "provisional_manifest.json").read_text())
    identities = {
        entry["identity"][1]: tuple(entry["identity"]) for entry in manifest["entries"]
    }
    requests = [
        (identities["sample-04549"], 194),
        (identities["sample-04549"], 194),
        (identities["sample-00000"], 2),
        (identities["sample-04549"], 194),
    ]
    corpus = PreparedStage2Corpus(
        args.corpus, args.provisional, native_backend="v2", record_cache_bytes=8 << 20
    )
    records = []
    for key, action in requests:
        started = time.perf_counter()
        state, brep = corpus.state_for(key, action)
        records.append(
            {
                "identity": key,
                "action": action,
                "seconds": time.perf_counter() - started,
                "owner_cache_bytes": corpus._record_cache.owner_bytes,
                "owner_cache_hits": corpus._record_cache.hits,
                "owner_cache_misses": corpus._record_cache.misses,
                "owner_cache_evictions": corpus._record_cache.evictions,
                "cache_stats": dict(corpus.cache_stats),
            }
        )
        del state, brep
    result = {
        "owner_cache_budget_bytes": 8 << 20,
        "record_cache_capacity": 1,
        "verified_stat_receipt_capacity": 64,
        "requests": records,
        "rehash_reused_record": records[-1]["cache_stats"]["pack_hashes"] == 2,
        "verification_boundary": "first entry per process or after 64-receipt LRU eviction; stat checked each access",
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
