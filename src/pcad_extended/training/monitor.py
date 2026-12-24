"""Mirror the existing rank-zero JSONL metrics into TensorBoard, live or offline."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import warnings


def scalars(row):
    kind = row["kind"]
    if kind == "train":
        group = "train"
    elif kind == "teacher_forced_validation":
        group = "val/" + row["scope"]
    else:
        return {}
    values = {key: row.get(key) for key in ("loss", "value_loss", "pointer_loss")}
    if kind == "train":
        for key in (
            "gradient_norm",
            "actions_per_second",
            "seconds",
            "tokens",
            "pointer_events",
            "fallback_actions",
            "nonfinite_skipped_this_update",
            "gradient_recovery",
        ):
            values[key] = row.get(key)
        for name, norm in row.get("module_gradients", {}).items():
            values["grad/" + name] = norm
        if row.get("peak_bytes"):
            values["peak_allocated_GiB"] = max(row["peak_bytes"]) / 2**30
        for name, rate in row.get("learning_rates", {}).items():
            values["lr/" + name] = rate
    else:
        for key in (
            "value_accuracy",
            "pointer_positive_accuracy",
            "seconds",
            "skipped",
        ):
            values[key] = row.get(key)
        for key, metric in row["breakdown"].items():
            values["counts/" + key] = metric["count"]
            if metric["count"]:
                values[key] = metric["mean"]
        if (
            "end/terminal_probability" in values
            and "end/unfinished_probability" in values
        ):
            values["end/separation"] = (
                values["end/terminal_probability"]
                - values["end/unfinished_probability"]
            )
        names = row["breakdown"].get("action_name_accuracy")
        if names and row.get("token_count", 0) > names["count"]:
            values["nonfirst_accuracy"] = (row["token_correct"] - names["sum"]) / (
                row["token_count"] - names["count"]
            )
    return {
        f"{group}/{k}": float(v)
        for k, v in values.items()
        if v is not None and math.isfinite(v)
    }


def segments(folder):
    # A restart discards the previous attempt after its checkpoint, not just duplicate rows.
    files = sorted(
        folder.glob("metrics-*-*.jsonl"), key=lambda p: int(p.stem.split("-")[-1])
    )
    if not files:
        raise FileNotFoundError(f"no metrics logs in {folder}")
    lineage = []
    for path in files:
        start = int(path.stem.split("-")[1])
        while lineage and lineage[-1][0] >= start:
            lineage.pop()
        lineage.append((start, path))
    for i, (start, path) in enumerate(lineage):
        end = lineage[i + 1][0] if i + 1 < len(lineage) else math.inf
        with path.open() as fp:
            for line in fp:
                if not line.endswith("\n"):
                    warnings.warn(f"ignoring interrupted final line of {path}")
                    break
                row = json.loads(line)
                if row.get("kind") not in ("train", "teacher_forced_validation"):
                    continue
                if start < row["step"] <= end:
                    yield row


def writer(folder, resume=None):
    deps = os.environ.get("PCAD_TB_DEPS")
    if deps and deps not in sys.path:
        sys.path.append(deps)
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(
        log_dir=str(folder),
        purge_step=resume + 1 if resume is not None else None,
        max_queue=256,
        flush_secs=30,
    )


def write(tb, row):
    from tensorboard.compat.proto.summary_pb2 import Summary

    # One event per update keeps small writes off the shared filesystem.
    values = [Summary.Value(tag=k, simple_value=v) for k, v in scalars(row).items()]
    if not values:
        return
    tb.file_writer.add_summary(Summary(value=values), row["step"])
    if row["kind"] != "train":
        tb.flush()


class LiveMonitor:
    """Keep optional event I/O failures out of the optimizer and resume path."""

    def __init__(self, folder, resume):
        self.tb = None
        if os.environ.get("PCAD_TENSORBOARD", "1") == "0":
            return
        try:
            self.tb = writer(folder / "tensorboard", resume)
        except Exception as exc:
            warnings.warn(f"TensorBoard unavailable; JSONL continues: {exc}")

    def emit(self, row):
        if self.tb is not None:
            try:
                write(self.tb, row)
            except Exception as exc:
                warnings.warn(f"TensorBoard disabled; JSONL continues: {exc}")
                self.close()

    def close(self):
        if self.tb is not None:
            try:
                self.tb.close()
            except Exception as exc:
                warnings.warn(f"TensorBoard close failed: {exc}")
            self.tb = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if any(args.output.glob("events.out.tfevents.*")):
        parser.error("choose a fresh directory to avoid duplicate points")
    with writer(args.output) as tb:
        for row in segments(args.logs):
            write(tb, row)


if __name__ == "__main__":
    main()
