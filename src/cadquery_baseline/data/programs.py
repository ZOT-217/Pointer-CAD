"""Complete-program dataset. No B+ models, GT states or target truncation."""

import io
import re
from PIL import Image
from cad_mllm_assets import read_bytes
from cadquery_baseline.data.records import record_key

INSTRUCTION = (
    "Construct the CAD object shown in these eight ordered views. Return only a complete "
    "executable CadQuery Python program, without Markdown or explanation. Preserve all "
    "construction details and assign the final object to result."
)


def normalize(raw):
    return (
        raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
        + "\n"
    )


def read_program(record):
    return normalize(read_bytes(record["assets"]["cadquery"]))


def read_images(record):
    def view_index(locator):
        if "view_index" in locator:
            return locator["view_index"]
        match = re.search(
            r"view_?(\d+)\.(?:png|jpg)$", locator.get("member", locator.get("path", ""))
        )
        if match is None:
            raise ValueError("RGB locator has no view index")
        return int(match.group(1))

    views = sorted(record["assets"]["rgb"], key=view_index)
    if [view_index(x) for x in views] != list(range(8)):
        raise ValueError(
            f"{record_key(record)}: exactly eight distinct ordered views required"
        )
    images = []
    for view in views:
        with Image.open(io.BytesIO(read_bytes(view))) as image:
            images.append(image.convert("RGB"))
    return images


def prompt(processor, record):
    images = read_images(record)
    messages = [
        {
            "role": "user",
            "content": [
                *[{"type": "image", "image": x} for x in images],
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = processor(text=[text], images=images, return_tensors="pt")
    if batch["image_grid_thw"].shape[0] != 8:
        raise ValueError("processor must produce eight grids")
    return batch


def encode(processor, record, max_length):
    import torch

    batch = prompt(processor, record)
    prefix = batch["input_ids"].shape[1]
    code = read_program(record)
    target = processor.tokenizer(
        code + "<|im_end|>", add_special_tokens=False, return_tensors="pt"
    )["input_ids"]
    length = prefix + target.shape[1]
    if length > max_length:
        raise ValueError(
            f"OUT_OF_CONTEXT {record_key(record)}: {length} > {max_length}; complete target retained"
        )
    batch["input_ids"] = torch.cat([batch["input_ids"], target], dim=1)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = torch.cat(
            [batch["mm_token_type_ids"], torch.zeros_like(target)], dim=1
        )
    batch["labels"] = batch["input_ids"].clone()
    batch["labels"][:, :prefix] = -100
    return batch, {
        "prompt_tokens": prefix,
        "program_tokens": target.shape[1],
        "total_tokens": length,
    }
