"""Normalize each geometry call independently in training, validation and rollout."""

from torch import nn
from torch.nn import functional as F


class _GeometryBatchNorm:
    """Keep training and checkpoint buffers, never use historical moments at eval."""

    def forward(self, value):
        if self.training:
            return super().forward(value)
        self._check_input_dim(value)
        # training=True selects the current moments. None prevents buffer writes.
        return F.batch_norm(
            value, None, None, self.weight, self.bias, training=True, eps=self.eps
        )


class GeometryBatchNorm1d(_GeometryBatchNorm, nn.BatchNorm1d):
    def forward(self, value):
        # A single pooled entity has no between-row variance. Normalize its
        # channels with the existing affine parameters, in train and eval.
        # Convolutional [N, C, L] inputs still have L spatial observations.
        if value.ndim == 2 and value.shape[0] == 1:
            return F.layer_norm(
                value, (self.num_features,), self.weight, self.bias, self.eps
            ).to(value.dtype)
        return super().forward(value)


class GeometryBatchNorm2d(_GeometryBatchNorm, nn.BatchNorm2d):
    pass


class SurfaceInputBatchNorm(nn.BatchNorm2d):
    """Use FP64 for the first surface layer: finite curvature can overflow FP32 variance."""

    def __init__(self, num_features, **kwargs):
        super().__init__(num_features, **kwargs)
        if self.track_running_stats:
            self.running_mean = self.running_mean.double()
            self.running_var = self.running_var.double()

    def forward(self, value):
        self._check_input_dim(value)
        update = self.training and self.track_running_stats
        factor = 0.0 if self.momentum is None else self.momentum
        if update:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:
                factor = 1.0 / float(self.num_batches_tracked)
        result = F.batch_norm(
            value.double(),
            self.running_mean if update else None,
            self.running_var if update else None,
            self.weight.double() if self.weight is not None else None,
            self.bias.double() if self.bias is not None else None,
            training=True,
            momentum=factor,
            eps=self.eps,
        )
        return result.to(value.dtype)
