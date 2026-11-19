"""RGB/point conditioning reused from the existing PCAD Image+PC adapter.

The point encoder/reducer/projectors are identical to the Image+PC → CQ path.
Only the task instruction/output objective is PCAD-specific.
"""

import io
import re
import torch
from PIL import Image
from .pointcloud import load_pointcloud
from scripts.mixed500k_asset_reader import read_bytes
from models.crs_pointercad.sequence import POINTERCAD_SYSTEM_INSTRUCTION


def ordered_rgb(refs):
    # Published direct locators carry view_index; packed locators carry view_XX
    # in their exact tar member name. Both preserve the audited 00..07 order.
    def index(ref):
        if "view_index" in ref:
            return int(ref["view_index"])
        match = re.search(
            r"view_?(\d+)\.(?:png|jpg)$", ref.get("member", ref.get("path", ""))
        )
        if not match:
            raise ValueError("missing_canonical_view_identity")
        return int(match.group(1))

    ordered = sorted(refs, key=index)
    if [index(ref) for ref in ordered] != list(range(8)):
        raise ValueError("eight_canonical_views_required")
    return ordered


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


def multimodal_inputs(processor, record, device, *, use_point=True):
    refs = ordered_rgb(record["assets"]["rgb"])
    images = []
    for ref in refs:
        with Image.open(io.BytesIO(read_bytes(ref))) as image:
            if image.size != (256, 256):
                raise ValueError("canonical_rgb_must_be_256x256")
            images.append(image.convert("RGB"))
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
