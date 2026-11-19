"""Bounded actual-Qwen input causality checks used by the engineering smoke."""

from dataclasses import replace
import torch
import torch.nn.functional as F

from models.crs_pointercad import ExecutionState, PointerType
from models.crs_pointercad.training_v05 import action_inputs_v05, text_logits
from models.crs_pointercad.native_v05 import require


def check_model_causality(model, corpus, collator):
    model.eval()
    device = next(model.parameters()).device
    checks = []
    pending = {"record", "scalar", "pointer", "pointer_marker"}
    for key, record in sorted(corpus.records.items()):
        if not pending:
            break
        sequence = corpus.collate_record(key, collator)
        visual = model.encode_visual(sequence.pixel_values, sequence.image_grid_thw)
        for action in sequence.action_boundaries:
            targets = {}
            for category, positions in (
                ("record", sequence.structured_record_positions),
                ("scalar", sequence.scalar_positions),
                ("pointer", sequence.pointer_positions),
                ("pointer_marker", sequence.pointer_positions),
            ):
                if category in pending:
                    targets[category] = next(
                        (t for t in positions if t.action_index == action.action_index),
                        None,
                    )
            targets = {k: v for k, v in targets.items() if v is not None}
            if not targets:
                continue
            state, brep = corpus.state_for(key, action.action_index)
            ids, mask, local = action_inputs_v05(
                sequence, action.action_index, device=device
            )
            pointers = [
                (i, t)
                for i, t in enumerate(sequence.pointer_positions)
                if t.action_index == action.action_index
            ]
            specs = [
                {
                    "position": local(t.model_position),
                    "feedback_position": sequence.feedback_positions[i]
                    - action.start
                    + sequence.conditioning_end,
                    "pointer_type": PointerType("PTR_" + t.target_candidate["kind"]),
                    "target_index": t.target_index,
                }
                for i, t in pointers
            ]

            def forward(values, slots):
                return model.forward_ragged(
                    input_ids=values,
                    attention_mask=mask,
                    states=[state],
                    pointer_specs=[slots],
                    breps=[brep],
                    pixel_values=sequence.pixel_values,
                    image_grid_thw=sequence.image_grid_thw,
                    context_positions=[sequence.context_position],
                    visual_token_positions=[sequence.visual_token_positions],
                    visual_features=visual,
                )

            with torch.no_grad():
                original = forward(ids, specs)
                for category, target in targets.items():
                    site = local(target.model_position)
                    slots = [dict(s) for s in specs]
                    values = ids.clone()
                    if category == "pointer_marker":
                        grammar = next(
                            g
                            for g in sequence.grammar_positions
                            if g.command_position == target.command_position
                        )
                        site = local(grammar.model_position)
                    if category == "pointer":
                        slot_index = next(
                            j for j, (_, t) in enumerate(pointers) if t == target
                        )
                        source = record.supervision["pointer_targets"][
                            target.source_index
                        ]
                        bank = record.supervision["candidate_banks"][
                            source["candidate_bank"]
                        ]
                        if len(bank["candidates"]) < 2:
                            continue
                        slots[slot_index]["target_index"] = (
                            slots[slot_index]["target_index"] + 1
                        ) % len(bank["candidates"])
                    else:
                        values[:, site + 1 :] = collator.tokenizer(
                            "0", add_special_tokens=False
                        )["input_ids"][0]
                    require(
                        torch.equal(ids[:, : site + 1], values[:, : site + 1]),
                        "causality check changed legitimate prefix",
                    )
                    before_positions = model._vlm_position_ids(
                        ids, mask, sequence.image_grid_thw
                    )
                    after_positions = model._vlm_position_ids(
                        values, mask, sequence.image_grid_thw
                    )
                    require(
                        torch.equal(
                            before_positions[..., : site + 1],
                            after_positions[..., : site + 1],
                        ),
                        "future values changed prefix multimodal positions",
                    )
                    changed = forward(values, slots)
                    one, two = (
                        original.hidden_states[0, site],
                        changed.hidden_states[0, site],
                    )
                    torch.testing.assert_close(one, two, rtol=1e-4, atol=3e-4)
                    if category == "pointer":
                        torch.testing.assert_close(
                            original.pointer_logits[slot_index],
                            changed.pointer_logits[slot_index],
                            rtol=1e-4,
                            atol=3e-4,
                        )
                    checks.append(
                        {
                            "channel": category,
                            "identity": key,
                            "action_index": action.action_index,
                            "prediction_position": site,
                            "prefix_input_ids_identical": True,
                            "prefix_rope_identical": True,
                            "max_hidden_abs_delta": float((one - two).abs().max()),
                            "atol": 3e-4,
                            "rtol": 1e-4,
                        }
                    )
                    pending.remove(category)
                    del changed
                del original
    require(not pending, "real-record causality checks lack representative targets")
    # Real Qwen language-head path on constructed variable TEXT; no claim that
    # these TEXT labels or images exist in the eleven certified CAD records.
    encoded = collator.tokenizer(
        'MODE "arbitrary \\u6587\\ntext"', add_special_tokens=False
    )["input_ids"]
    ids = torch.tensor([encoded], device=device)
    output = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=[ExecutionState()],
        pointer_specs=[[]],
    )
    logits = text_logits(model, output.hidden_states[0, :-1])
    prefix_length = len(
        collator.tokenizer("MODE ", add_special_tokens=False)["input_ids"]
    )
    site = min(prefix_length - 1, ids.shape[1] - 2)
    changed_ids = ids.clone()
    changed_ids[:, site + 1 :] = collator.tokenizer("x", add_special_tokens=False)[
        "input_ids"
    ][0]
    with torch.no_grad():
        changed = model.forward_ragged(
            input_ids=changed_ids,
            attention_mask=torch.ones_like(ids),
            states=[ExecutionState()],
            pointer_specs=[[]],
        )
        changed_logits = text_logits(model, changed.hidden_states[0, site : site + 1])
        torch.testing.assert_close(
            logits[site : site + 1], changed_logits, rtol=1e-4, atol=3e-4
        )
        text_delta = float((logits[site : site + 1] - changed_logits).abs().max())
    loss = F.cross_entropy(logits, ids[0, 1:])
    require(bool(torch.isfinite(loss)), "nonfinite constructed TEXT language loss")
    loss.backward()
    require(
        any(
            p.grad is not None and bool(torch.count_nonzero(p.grad))
            for n, p in model.named_parameters()
            if "lora_" in n
        ),
        "constructed TEXT loss has no language-LoRA gradient",
    )
    checks.append(
        {
            "channel": "TEXT_fixture_only",
            "subtokens": len(encoded) - 1,
            "loss": float(loss.detach()),
            "language_lora_gradient": True,
            "next_subtoken_logit_max_delta": text_delta,
        }
    )
    model.zero_grad(set_to_none=True)
    model.train()
    return checks
