"""Semantic checks for action-local bank reuse and experimental Qwen batching."""

from copy import deepcopy

import pytest
import torch

from models.crs_pointercad import CRSExpandedPointerCAD
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.sequence import frozen_grammar_vocabulary
from models.crs_pointercad.training_v05 import (
    training_action_loss_v06,
    training_action_losses_v06,
)
from scripts.pointer_v05_ddp import ActionLossModule
from pcad_extended.training.batching import ActionBatchPolicy, action_optimizer_update
from test_pointer_v06_consumer import SMOKE_SELECTION, collate


@pytest.mark.parametrize(
    "optimization", ["banks", "batch", "integrated", "integrated-fallback"]
)
def test_certified_optimization_preserves_losses_gradients_and_bn(optimization):
    if not SMOKE_SELECTION.is_file():
        pytest.skip("small certified Native selection unavailable")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    corpus = None
    try:
        torch.manual_seed(20261026)
        selection = load_v06_selection(SMOKE_SELECTION)
        corpus = CertifiedPointerV06Corpus(selection, split="train")
        grammar = frozen_grammar_vocabulary(
            [next(iter(corpus.records.values())).supervision]
        )
        model = CRSExpandedPointerCAD(
            hidden_dim=16,
            grammar_vocab_size=len(grammar),
            numeric_profile="v05",
            vocab_size=256,
            use_native_brep=True,
            registry_context_mode="TYPE_POOLED",
            edge_owner_context=True,
        )
        model.train()
        model.base_model.eval()  # Tiny backbone's attention has functional dropout too.
        # Batch shape changes RNG consumption. Disable stochastic layers only,
        # retaining Native BatchNorm's training behavior in this equivalence test.
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
        requests = []
        for row, action in ((0, 3), (1, 2)):
            key = tuple(selection["records"][row]["identity"])
            record = corpus.records[key].supervision
            state, brep = corpus.state_for(key, action)
            requests.append((collate(record), record, action, state, brep, None))
        initial = deepcopy(model.state_dict())
        model.reuse_action_banks = False if optimization == "banks" else True
        reference = []
        for item in requests:
            loss, _ = training_action_loss_v06(
                model, *item[:5], visual_features=item[5], collect_metrics=False
            )
            reference.append(loss.detach())
            (loss / len(requests)).backward()
        if optimization.startswith("integrated"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        buffers = {n: b.clone() for n, b in model.named_buffers()}
        model.load_state_dict(initial)
        model.zero_grad(set_to_none=True)
        model.reuse_action_banks = True
        if optimization.startswith("integrated"):
            wrapper = ActionLossModule(
                model,
                lambda m, *a, **kw: training_action_loss_v06(
                    m, *a, collect_metrics=False, **kw
                ),
                batch_loss_fn=training_action_losses_v06,
            )
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
            stats = action_optimizer_update(
                wrapper,
                model,
                optimizer,
                scheduler,
                requests,
                prepare=lambda x: x,
                policy=ActionBatchPolicy(
                    2,
                    max_padded_tokens=1 if optimization.endswith("fallback") else 2304,
                ),
                world_size=1,
                global_action_count=len(requests),
                device=torch.device("cpu"),
            )
            actual = [torch.tensor(v) for v in stats["losses"]]
            assert stats["batched_actions"] == (
                0 if optimization.endswith("fallback") else 2
            )
            assert stats["fallback_actions"] == (
                2 if optimization.endswith("fallback") else 0
            )
            assert scheduler.last_epoch == 1
        elif optimization == "banks":
            actual = []
            for item in requests:
                loss, _ = training_action_loss_v06(
                    model, *item[:5], visual_features=item[5], collect_metrics=False
                )
                actual.append(loss)
                (loss / len(requests)).backward()
        else:
            actual = training_action_losses_v06(model, requests)
            torch.stack(actual).mean().backward()
        torch.testing.assert_close(
            torch.stack(actual), torch.stack(reference), atol=1e-5, rtol=1e-5
        )
        assert grads.keys() == {
            n for n, p in model.named_parameters() if p.grad is not None
        }
        for n, p in model.named_parameters():
            if n in grads:
                torch.testing.assert_close(
                    p.grad,
                    grads[n],
                    atol=2e-5,
                    rtol=2e-4,
                    msg=lambda msg: n + ": " + msg,
                )
        for n, b in model.named_buffers():
            torch.testing.assert_close(b, buffers[n], atol=0, rtol=0)
    finally:
        if corpus is not None:
            corpus.close()
        torch.set_num_threads(previous_threads)
