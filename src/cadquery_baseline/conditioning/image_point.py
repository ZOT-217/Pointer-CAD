"""Optional surface conditioning for the unchanged one-shot Qwen trainer.

Ordinary accounting IDs occupy soft slots after the complete RGB/text prompt.
An embedding hook replaces only those slots on prefill. HF still owns image
merging, mRoPE, masks, causal loss and the hybrid generation cache.
"""

from contextlib import contextmanager
from functools import lru_cache

import torch
from torch import nn

from cadquery_baseline.data.records import supplement_record
from cadquery_baseline.run_io import file_sha256
from cadquery_baseline.conditioning.pointcloud_encoder import (
    FrozenUtonia,
    PointCloud,
    PointCloudConditioner,
    load_pointcloud,
    spatial_reduce,
)

FORMAT = "exp3-image-point-ddp-v1"


def enabled(config):
    return bool(config.get("pointcloud", {}).get("enabled", False))


@lru_cache(maxsize=4)
def verify_supplement(path, expected):
    if file_sha256(path) != expected:
        raise ValueError("point-cloud supplement changed")


def input_record(record, config):
    """Resolve metadata, then discard every non-input asset before generation."""
    pc = config["pointcloud"]
    if pc.get("supplement"):
        verify_supplement(pc["supplement"], pc["supplement_sha256"])
        record = supplement_record(record, pc["supplement"])
    return {k: record[k] for k in ("source", "record_key", "variant_id")} | {
        "assets": {
            k: v
            for k, v in record["assets"].items()
            if k in ("rgb", "pointcloud_surface")
        }
    }


def add_points(batch, record, config, prefix, *, generation_budget=0):
    pc = config["pointcloud"]
    cloud = load_pointcloud(
        input_record(record, config),
        required=pc["missing"] == "error",
        supplement=False,
    )
    if pc["missing"] not in ("error", "image_only"):
        raise ValueError("explicit missing-point policy required")
    # Physical slots are never padded: masked steps still advance DeltaNet state.
    count = 0
    if cloud is not None:
        capacity = (
            config["max_length"] - batch["input_ids"].shape[1] - generation_budget
        )
        count = min(pc["tokens"], capacity, len(torch.unique(cloud.coord, dim=0)))
        if count < pc.get("min_tokens", 1):
            raise ValueError(
                f"POINT_CONTEXT_EXHAUSTED {record['record_key']}: no room for one point token; target retained"
            )
    ids = batch["input_ids"]
    slots = ids.new_full((1, count), pc["accounting_token_id"])
    for field, fill in [
        ("input_ids", pc["accounting_token_id"]),
        ("attention_mask", 1),
        ("mm_token_type_ids", 0),
        ("labels", -100),
    ]:
        if field in batch:
            value = batch[field]
            batch[field] = torch.cat(
                (
                    value[:, :prefix],
                    slots.new_full(slots.shape, fill),
                    value[:, prefix:],
                ),
                1,
            )
    batch["point_start"] = ids.new_tensor(prefix)
    batch["point_count"] = ids.new_tensor(count)
    if cloud is not None:
        batch["point_coord"], batch["point_color"], batch["point_normal"] = (
            cloud.tensors("cpu")
        )
    return batch, count


def encode(processor, record, config):
    from cadquery_baseline.data.programs import encode as baseline_encode

    batch, stats = baseline_encode(processor, record, config["max_length"])
    if not enabled(config):
        return batch, stats
    batch, count = add_points(batch, record, config, stats["prompt_tokens"])
    return batch, {
        **stats,
        "image_text_prompt_tokens": stats["prompt_tokens"],
        "point_tokens": count,
        "prompt_tokens": stats["prompt_tokens"] + count,
        "total_tokens": stats["total_tokens"] + count,
    }


def prompt(processor, record, config, generation_budget):
    from cadquery_baseline.data.programs import prompt as baseline_prompt

    # Only RGB/surface locators reach either loader. No GT program is read.
    slim = input_record(record, config)
    batch = baseline_prompt(processor, slim)
    # slim already carries the resolved locator; avoid a second provenance join.
    local = {**config, "pointcloud": {**config["pointcloud"], "supplement": None}}
    return add_points(
        batch,
        slim,
        local,
        batch["input_ids"].shape[1],
        generation_budget=generation_budget,
    )


class ImagePointModel(nn.Module):
    def __init__(self, qwen, config):
        super().__init__()
        self.qwen = qwen
        self.point_config = dict(config["pointcloud"])
        pc = self.point_config
        for field, expected in {
            "kind": "surface",
            "min_tokens": 1,
            "frame": "CAD_WORLD_M",
            "center": False,
            "scale": 1.0,
            "encoder_package": "point-transformer-v3==0.1.2",
        }.items():
            if pc.get(field) != expected:
                raise ValueError(f"unsupported point configuration: {field}")
        if pc.get("reduction") not in {
            "deterministic_fps_voronoi",
            "deterministic_fps_anchor",
        }:
            raise ValueError("unsupported point feature reduction")
        excluded = {
            qwen.config.image_token_id,
            qwen.config.video_token_id,
            qwen.config.vision_start_token_id,
            qwen.config.vision_end_token_id,
        }
        if (
            pc["accounting_token_id"] in excluded
            or not 0 <= pc["accounting_token_id"] < qwen.config.text_config.vocab_size
        ):
            raise ValueError("point accounting ID must be an existing ordinary token")
        if not 1 <= pc["tokens"] <= 512:
            raise ValueError("point token budget must be in [1,512]")
        device = qwen.get_input_embeddings().weight.device
        # Preserve baseline LoRA initialization/RNG; new modules have their own seed.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            encoder = FrozenUtonia(
                weights=pc["weights"],
                device="cpu",
                grid_size_m=pc["grid_size_m"],
                relative_grid=pc.get("relative_grid"),
            )
            self.pointcloud = PointCloudConditioner(
                encoder,
                pc["feature_dim"],
                qwen.config.text_config.hidden_size,
                pc["tokens"],
            )
        self.pointcloud.to(device)

    @property
    def model(self):
        return self.qwen.model

    @property
    def config(self):
        return self.qwen.config

    def train(self, mode=True):
        super().train(mode)
        self.model.visual.eval()
        return self

    def _project(self, coord, color, normal, count):
        features, xyz = self.pointcloud.encoder(PointCloud(coord, color, normal))
        if features.shape[1] != self.pointcloud.feature_dim:
            raise ValueError("pretrained encoder width differs from measured config")
        pooled, geometry, mask = spatial_reduce(
            features,
            xyz,
            count,
            anchor_features=self.point_config["reduction"]
            == "deterministic_fps_anchor",
        )
        if not mask.all():
            raise ValueError("point slots must all be occupied")
        parameter = self.pointcloud.feature_projector[1].weight
        pooled, geometry = [x.to(parameter) for x in (pooled, geometry)]
        return self.pointcloud.feature_projector(
            pooled
        ) + self.pointcloud.coordinate_projector(geometry)

    @contextmanager
    def _soft_prompt(
        self,
        inputs,
        point_start,
        point_count,
        point_coord=None,
        point_color=None,
        point_normal=None,
    ):
        count, start = int(point_count), int(point_start)
        ids = inputs["input_ids"]
        if ids.shape[0] != 1 or start < 0 or start + count > ids.shape[1]:
            raise ValueError(
                "one complete record and valid point slot boundary required"
            )
        tokens = (
            self._project(point_coord, point_color, point_normal, count)
            if count
            else None
        )
        # Explicit zero derivatives keep DDP's fixed parameter set valid for
        # missing-cloud microsteps; no dummy token or alternate loss is added.
        zero = (
            sum(
                p.reshape(-1)[0] * 0
                for p in self.pointcloud.parameters()
                if p.requires_grad
            )
            if not count
            else None
        )
        calls = 0

        def replace(module, args, output):
            nonlocal calls
            if calls:
                return output  # cache decoding: never reinsert point tokens
            if output.shape[:2] != ids.shape:
                raise ValueError("soft point injection requires full prompt prefill")
            calls += 1
            if tokens is None:
                return output + zero.to(output)
            return torch.cat(
                (
                    output[:, :start],
                    tokens.to(output)[None],
                    output[:, start + count :],
                ),
                1,
            )

        handle = self.qwen.get_input_embeddings().register_forward_hook(replace)
        try:
            yield
            if calls != 1:
                raise RuntimeError("expected one soft prompt injection")
        finally:
            handle.remove()

    def forward(
        self,
        *,
        point_start,
        point_count,
        point_coord=None,
        point_color=None,
        point_normal=None,
        **inputs,
    ):
        with self._soft_prompt(
            inputs, point_start, point_count, point_coord, point_color, point_normal
        ):
            return self.qwen(**inputs)

    def generate(
        self,
        *,
        point_start,
        point_count,
        point_coord=None,
        point_color=None,
        point_normal=None,
        **inputs,
    ):
        with self._soft_prompt(
            inputs, point_start, point_count, point_coord, point_color, point_normal
        ):
            return self.qwen.generate(**inputs)
