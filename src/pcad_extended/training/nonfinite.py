"""Action-local numerical recovery; no sampler changes or target modifications."""

import torch
from torch import nn
from pcad_extended.training.distributed import rng_state, restore_rng


class ForwardState:
    """Only mutable BN statistics and RNG; frozen features need no rollback."""

    def __init__(self, model):
        self.device = next(model.parameters()).device
        self.rng = rng_state(self.device)
        self.buffers = [
            (m, name, b.detach().clone())
            for m in model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
            for name, b in m.named_buffers(recurse=False)
        ]

    def restore(self):
        with torch.no_grad():
            for module, name, value in self.buffers:
                # Replace the buffer: earlier healthy graphs may retain its
                # old tensor for backward. No in-place version-counter changes.
                setattr(module, name, value.clone())
        restore_rng(self.rng, self.device)


def finite_tensors(values):
    flags = [
        torch.isfinite(t).all()
        for t in values
        if t is not None and t.is_floating_point()
    ]
    return not flags or bool(torch.stack(flags).all())


def require_finite_parameters(model):
    # Failure path only. A broken model cannot be repaired by skipping data.
    if not finite_tensors(model.parameters()):
        raise FloatingPointError(
            "nonfinite model parameters; action skipping is unsafe"
        )


class ActionRecovery:
    """Opt-in PCAD adapter for the existing DDP optimizer update.

    Forward recovery happens INSIDE the wrapper, before DDP sees its output.
    After a nonfinite gradient the completed reducer is safe to reuse: restore
    the whole block, probe singleton derivatives without DDP/optimizer updates,
    then replay healthy actions through the original wrapped update, once only.
    """

    def __init__(self, module, on_skip):
        self.module = module
        self.model = module.model
        self.on_skip = on_skip
        self.rejected = {}
        self.items = []

    def begin(self, items):
        self.items = items
        self.rejected = {}
        self.state = ForwardState(self.model)
        self.detail_start = len(self.module.details)
        self.module.recovery = self

    def reject(self, item, reason):
        key = id(item)
        if key not in self.rejected:
            self.rejected[key] = reason
            self.on_skip(item, reason)

    def forward(self, items):
        if any(id(item) in self.rejected for item in items):
            return self.singles(items)
        state = ForwardState(self.model)
        losses, details = self.module.compute(items)
        if bool(torch.isfinite(losses).all()):
            return losses, details
        require_finite_parameters(self.model)
        state.restore()
        # Never attach a rejected NaN graph to the returned DDP output.
        del losses, details
        if len(items) > 1:
            return self.singles(items)
        self.reject(items[0], "nonfinite_forward_loss")
        return self.module.idle(), []

    def singles(self, items):
        outputs, details = [], []
        for item in items:
            if id(item) in self.rejected:
                losses, rows = self.module.idle(), []
            else:
                losses, rows = self.forward([item])
            outputs.append(losses.reshape(-1))
            details.extend(rows)
        return torch.cat(outputs), details

    def recover_gradients(self, scale):
        require_finite_parameters(self.model)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.model.zero_grad(set_to_none=True)
        try:
            for item in self.items:
                if item is None or id(item) in self.rejected:
                    continue
                self.state.restore()
                losses, _ = self.forward([item])
                if id(item) not in self.rejected:
                    grads = torch.autograd.grad(
                        losses.sum() * scale, params, allow_unused=True
                    )
                    if not finite_tensors(grads):
                        self.reject(item, "nonfinite_singleton_gradient")
                    del grads
                del losses
        finally:
            self.state.restore()
            del self.module.details[self.detail_start :]
            self.model.zero_grad(set_to_none=True)
        # If singletons are healthy, replay singles (a batch-only instability).
        return [None if id(item) in self.rejected else item for item in self.items]
