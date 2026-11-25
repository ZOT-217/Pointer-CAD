"""Four CPU ranks: compare accumulated uneven DDP updates to serial reference."""

import copy
from types import SimpleNamespace
from unittest.mock import patch
import torch
from test_pcad_rgb_point import tiny_model
from pcad_extended.representation.geometry_codec import tagged as T
from pcad_extended.representation.grammar import encode
from pcad_extended.conditioning.pointcloud import PointCloud
from pcad_extended.training.sampling import action_blocks
from pcad_extended.networks.checkpoint import inference_payload, load_model_state
from pcad_extended.training.distributed import Distributed, audit_gradients


def main():
    d = Distributed("cpu")
    torch.manual_seed(123)
    model = tiny_model()
    reference = copy.deepcopy(model)
    wrapped = d.wrap(model, unused=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.001
    )
    reference_optimizer = torch.optim.AdamW(
        [p for p in reference.parameters() if p.requires_grad], lr=0.001
    )
    key = {"kind": "BODY", "owner": "body_000001", "local_index": 0}

    def item(i):
        payload, _ = encode(
            T("st", bodies=[key], transform=T("move", vector=[0, 0, 0]))
        )
        payload["operation"] = "TransformFeature"
        if i % 3 == 0:
            payload = {"operation": "End", "value_ids": [18], "pointer_values": ["NA"]}
        inputs = {
            "input_ids": torch.tensor([[0, 1, 1, 0]]),
            "point_start": 1,
            "point_count": 2,
            "point_cloud": PointCloud(
                torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0]]) + i * 0.01
            ),
        }
        return inputs, payload, {"candidate_banks": {"BODY": [key]}}, "."

    # Use the actual terminal ID; no grammar hardcoding.
    from pcad_extended.representation.grammar import TOKEN_ID

    original = item

    def item(i):
        args = original(i)
        if i % 3 == 0:
            args[1]["value_ids"] = [TOKEN_ID["<em>"]]
        return args

    target = "pcad_extended.networks.qwen35."

    def language(backbone, embeddings, *args):
        return SimpleNamespace(last_hidden_state=embeddings.cumsum(1))

    try:
        with (
            patch(target + "position_ids", return_value=None),
            patch(target + "language_forward", side_effect=language),
        ):
            for block, per_rank, cursor in action_blocks(list(range(35)), 16, d.world):
                optimizer.zero_grad(set_to_none=True)
                reference_optimizer.zero_grad(set_to_none=True)
                local = per_rank[d.rank]
                steps = max(map(len, per_rank))
                for micro in range(steps):
                    args = item(local[micro]) if micro < len(local) else (None,) * 4
                    with d.no_sync(wrapped, micro == steps - 1):
                        loss, _ = wrapped(*args)
                        (loss * d.world / len(block)).backward()
                audit_gradients(model, d)
                for i in block:
                    loss, _ = reference(*item(i))
                    (loss / len(block)).backward()
                optimizer.step()
                reference_optimizer.step()
                for (name, p), (other, q) in zip(
                    model.named_parameters(), reference.named_parameters()
                ):
                    assert name == other
                    torch.testing.assert_close(
                        p, q, atol=2e-6, rtol=2e-5, msg=lambda msg: name + ":" + msg
                    )
                if cursor == 16:
                    # Exact checkpoint+optimizer round trip at a resume boundary.
                    payload = inference_payload(model, {"point_weights": "test"}, 1)
                    load_model_state(model, payload)
                    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            if d.rank == 0:
                print(
                    "PASS: 4-rank DDP equals serial, accumulation + unused branches + 3-action tail + checkpoint roundtrip",
                    flush=True,
                )
    finally:
        d.close()


if __name__ == "__main__":
    main()
