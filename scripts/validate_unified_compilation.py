"""Exact source-to-compiled identity, compressed positions and causal snapshots."""


def validate_compilation(source, payload):
    p = payload
    v = p["vocabulary"]
    ids = p["value_ids"]
    refs = p["entity_refs"]
    bounds = p["action_boundaries"]
    assert len(ids) == len(refs)
    assert p["candidate_banks"] == source["candidate_banks"], (
        "candidate identities/order changed"
    )
    assert len(bounds) == len(source["command"]["action_boundaries"])
    assert bounds[0]["start"] == 0 and bounds[-1]["end"] == len(ids)
    assert all(a["end"] == b["start"] for a, b in zip(bounds, bounds[1:]))
    targets = p["pointer_targets"]
    active = {i for i, x in enumerate(ids) if v[x].startswith("PTR_")}
    assert len(targets) == len(active) == len(source["pointer_targets"])
    assert {t["position"] for t in targets} == active
    assert all((r is not None) == (i in active) for i, r in enumerate(refs))
    for old, t in zip(source["pointer_targets"], targets):
        assert (
            t["target_candidate"] == old["target_candidate"]
            and t["candidate_bank"] == old["candidate_bank"]
        )
        ai = t["action_index"]
        b = bounds[ai]
        pos = t["position"]
        bank = p["candidate_banks"][t["candidate_bank"]]
        assert b["start"] <= pos < b["end"] and b["action_index"] == ai
        assert refs[pos] == t["target_candidate"] and v[ids[pos]] == "PTR_" + t["kind"]
        assert (
            bank["snapshot_step"] == ai
            and bank["execution_id"] == source["execution"]["execution_id"]
        )
        assert bank["candidates"][t["target_index"]]["key"] == t["target_candidate"]
    return {"actions": len(bounds), "pointers": len(targets), "tokens": len(ids)}
