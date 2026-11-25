"""Check model conditioning locators without loading assets or a model."""

import re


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


def _file_locator(ref):
    if not isinstance(ref, dict):
        return False
    path = ref.get("path") or ref.get("archive")
    if not isinstance(path, str) or not path:
        return False
    if "archive" not in ref and "offset" not in ref and "size" not in ref:
        return True
    offset = ref.get("offset", 0)
    size = ref.get("size")
    return type(offset) is int and offset >= 0 and type(size) is int and size > 0


def conditioning_coverage(assets):
    """Check the presence and shape of locators, not the asset contents."""
    refs = assets.get("rgb")
    rgb = isinstance(refs, (list, tuple)) and all(_file_locator(ref) for ref in refs)
    if rgb:
        try:
            ordered_rgb(refs)
        except (TypeError, ValueError):
            rgb = False
    return {
        "rgb": rgb,
        "pointcloud_surface": _file_locator(assets.get("pointcloud_surface")),
    }
