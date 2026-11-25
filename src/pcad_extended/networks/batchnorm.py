"""BatchNorm arithmetic for the unbounded Native surface-curvature channel."""

import torch
from torch import nn
from torch.nn import functional as F


class SurfaceInputBatchNorm(nn.BatchNorm2d):
    """Preserve BatchNorm semantics while avoiding FP32 variance overflow.

    Certified Native curvature can be finite at 2.8e20. Squaring it during
    ordinary FP32/BF16 BatchNorm overflows and may produce NaN embeddings.
    Only the first surface convolution's normalization needs wide statistics;
    affine parameters and returned activations retain their existing dtypes.
    State names/shapes match nn.BatchNorm2d so old checkpoints load directly.
    """

    def __init__(self, num_features, **kwargs):
        super().__init__(num_features, **kwargs)
        if self.track_running_stats:
            self.running_mean = self.running_mean.double()
            self.running_var = self.running_var.double()

    def forward(self, value):
        self._check_input_dim(value)
        factor = 0.0 if self.momentum is None else self.momentum
        if self.training and self.track_running_stats:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:
                factor = 1.0 / float(self.num_batches_tracked)
        batch_statistics = self.training or (
            self.running_mean is None and self.running_var is None
        )
        retain_buffers = not self.training or self.track_running_stats
        result = F.batch_norm(
            value.double(),
            self.running_mean if retain_buffers else None,
            self.running_var if retain_buffers else None,
            self.weight.double() if self.weight is not None else None,
            self.bias.double() if self.bias is not None else None,
            batch_statistics,
            factor,
            self.eps,
        )
        return result.to(value.dtype)
