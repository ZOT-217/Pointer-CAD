"""Exercise the real model input assembly with a small deterministic backbone."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from pcad_extended.networks.model import PCADModel, sigmoid_contrastive
from pcad_extended.representation.grammar import encode, TOKEN_ID
from pcad_extended.representation.geometry_codec import tagged as T

KEYS = [dict(kind="BODY", owner=f"body_{i:06d}", local_index=0) for i in (1, 2)]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(3, 4)
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=4), image_token_id=2
        )

    def get_input_embeddings(self):
        return self.embedding


class Geometry(nn.Module):
    def forward(self, *args):
        return {("BODY", k["owner"], 0): torch.eye(128)[i] for i, k in enumerate(KEYS)}


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.model = PCADModel(Backbone())
        self.model.geometry = Geometry()
        self.inputs = {"input_ids": torch.tensor([[0]])}
        self.snapshot = {"candidate_banks": {"BODY": KEYS}}
        self.calls = []

        def forward(model, embeddings, *args):
            self.calls.append(embeddings.detach().clone())
            return SimpleNamespace(last_hidden_state=embeddings)

        target = "pcad_extended.networks.qwen35."
        self.patches = [
            patch(target + "position_ids", return_value=None),
            patch(target + "language_forward", side_effect=forward),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_teacher_forcing_uses_selected_candidate_and_derived_slot(self):
        payload, _ = encode(
            T("st", bodies=[KEYS[1]], transform=T("move", vector=[0, 0, 0]))
        )
        payload["operation"] = "TransformFeature"
        payload["pointer_targets"][0]["slot"] = "intentionally_wrong"
        _, details = self.model.action_loss(
            self.inputs, payload, self.snapshot, ".", return_details=True
        )
        expected = self.model.value_embedding.weight[
            TOKEN_ID["<pbody>"]
        ] + self.model.feedback(torch.eye(128)[1])
        torch.testing.assert_close(details["inputs"][2], expected)
        self.assertEqual(details["slots"][0][2], 1)

    def test_contrastive_multi_positive_and_stability(self):
        scores = torch.tensor([0.0, 0.0, 0.0, 0.0], requires_grad=True)
        loss = sigmoid_contrastive(scores, [0, 2])
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(2.0).log())
        self.assertEqual(scores.grad.tolist(), [-0.125, 0.125, -0.125, 0.125])
        extreme = sigmoid_contrastive(torch.tensor([1000.0, -1000.0]), [1])
        self.assertTrue(torch.isfinite(extreme))
        self.assertEqual(float(extreme), 1000.0)

    def test_free_selection_feedback_and_no_repeat_mask(self):
        m = self.model
        m.eval()
        # Constant query points between candidates; the selected vector differs.
        with torch.no_grad():
            m.pointer_head.weight.zero_()
            m.pointer_head.weight[0, :] = 3
            m.pointer_head.weight[1, :] = 2
            m.start_embedding.fill_(1)
            m.value_embedding.weight.fill_(1)
            m.feedback.weight.zero_()
            m.feedback.weight[:, 0] = 0.25
        plan = [
            "<st>",
            "<pbody>",
            "<pbody>",
            "<end>",
            "<move>",
            "BIN_512",
            "BIN_512",
            "BIN_512",
            "<es>",
        ]
        counter = iter(plan)

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1))

            def forward(self, h):
                logits = torch.full((len(m.value_embedding.weight),), -100.0)
                logits[TOKEN_ID[next(counter)]] = 100.0
                return logits

        m.value_head = Head()
        ids, selected, _ = m.generate(self.inputs, self.snapshot, ".", use_cache=False)
        self.assertEqual(selected, ["NA", KEYS[0], KEYS[0]] + ["NA"] * 6)
        expected = m.value_embedding.weight[TOKEN_ID["<pbody>"]] + m.feedback(
            torch.eye(128)[0]
        )
        torch.testing.assert_close(self.calls[2][0, -1], expected)


if __name__ == "__main__":
    unittest.main()
