"""RGB/point conditioning reused from the existing PCAD Image+PC adapter.

The point encoder/reducer/projectors are identical to the Image+PC → CQ path.
Only the task instruction/output objective is PCAD-specific.
"""

import io
import numpy as np
import torch
from PIL import Image
from pcad_extended.conditioning.pointcloud import load_pointcloud
from pcad_extended.conditioning.assets import ordered_rgb
from cad_mllm_assets import read_bytes

# Exact system instruction from the original Pointer-CAD train.py input path.
POINTERCAD_SYSTEM_INSTRUCTION = (
    "You are an expert mechanical engineer. Based on the user's text requirements, "
    "generate the corresponding CAD model design."
)


def matched_record(record, canonical):
    if any(
        record[k] != canonical[k] for k in ("source", "record_key", "identity")
    ) or record["split"].replace("validation", "val") != canonical["split"].replace(
        "validation", "val"
    ):
        raise ValueError("record_identity_mismatch")
    if canonical["variant_id"] != "-".join(record["identity"][-2:]):
        raise ValueError("variant_identity_mismatch")
    rgb = ordered_rgb(record["assets"]["rgb"])
    if rgb != ordered_rgb(canonical["assets"]["rgb"]):
        raise ValueError("rgb_point_record_association_mismatch")
    return {
        **record,
        "assets": {
            k: v
            for k, v in canonical["assets"].items()
            if k in ("rgb", "pointcloud_surface")
        },
    }


def crop_views(images):
    """Keep the optical centre and a common scale across the eight cameras."""
    radius = 0
    for image in images:
        a = np.asarray(image, dtype=np.int16)
        mask = np.abs(a - a[0, 0]).max(axis=-1) > 12
        y, x = np.nonzero(mask)
        if not len(x):
            return images
        radius = max(
            radius,
            128 - int(x.min()),
            128 - int(y.min()),
            int(x.max()) - 127,
            int(y.max()) - 127,
        )
    radius = min(128, int(np.ceil(radius * 1.15)))
    box = (128 - radius, 128 - radius, 128 + radius, 128 + radius)
    return [im.crop(box).resize((256, 256), Image.Resampling.LANCZOS) for im in images]


def multimodal_inputs(
    processor, record, device, *, use_point=True, entity_prefix=False
):
    refs = ordered_rgb(record["assets"]["rgb"])
    images = []
    for ref in refs:
        with Image.open(io.BytesIO(read_bytes(ref))) as image:
            if image.size != (256, 256):
                raise ValueError("canonical_rgb_must_be_256x256")
            images.append(image.convert("RGB"))
    if entity_prefix:
        images = crop_views(images)
    cloud = load_pointcloud(record, required=True) if use_point else None
    if use_point and (len(cloud.coord) != 8192 or cloud.normal is None):
        raise ValueError("8192_surface_xyz_plus_normals_required")
    messages = [
        {"role": "system", "content": POINTERCAD_SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": [
                *({"type": "image"} for _ in images),
                {"type": "text", "text": "Construct the CAD model."},
            ],
        },
    ]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=[rendered], images=images, return_tensors="pt")
    slot = processor.tokenizer.encode(" ", add_special_tokens=False)
    if len(slot) != 1:
        raise ValueError("context_accounting_slot")
    start = inputs["input_ids"].shape[1]
    count = min(128, len(torch.unique(cloud.coord, dim=0))) if use_point else 0
    inputs["input_ids"] = torch.cat(
        (inputs["input_ids"], torch.full((1, count + 1), slot[0], dtype=torch.long)), 1
    )
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    # Ordinary visible accounting slots participate in the official Qwen mRoPE.
    inputs = dict(inputs.to(device))
    inputs.update(point_start=start, point_count=count)
    if use_point:
        inputs["point_cloud"] = cloud
    return inputs
