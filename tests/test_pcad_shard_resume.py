import errno
import json
import multiprocessing
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery2crs as cq
import pytest
from cadquery2crs.dataset.records import prepare_record
from cadquery2crs.production.pcad import run_shard


_compile = run_shard.compile_record


def interrupted_compile(row, destination):
    if row["record_key"] == "1":
        # Block until the parent has journaled the successful peer.
        root = destination.parent.parent
        for _ in range(300):
            if (root / "records.jsonl").stat().st_size:
                break
            time.sleep(0.01)
        destination.mkdir(parents=True)
        raise OSError(errno.ENOSPC, "injected")
    return _compile(row, destination)


@pytest.mark.skipif(
    multiprocessing.get_start_method() != "fork", reason="requires forked workers"
)
def test_parallel_resume_keeps_completed_supervision(tmp_path, monkeypatch):
    workspace = Path(os.environ.get("CAD_MLLM_WORKSPACE", "/mnt/afs/L202500475"))
    if not workspace.is_dir():
        pytest.skip("requires a local production AFS workspace")
    with TemporaryDirectory(prefix=".pcad-resume-test-", dir=workspace) as scratch:
        output = Path(scratch) / "build"
        source = tmp_path / "source.json"
        source.write_text(
            json.dumps(cq.Workplane("XY").box(2, 3, 4).to_crs().to_dict())
        )
        manifest = tmp_path / "records.jsonl"
        rows = []
        for i in range(2):
            row = prepare_record(
                dict(
                    source="fixture",
                    record_key=str(i),
                    split="train",
                    identity={},
                    assets={"crs": {"path": str(source)}},
                ),
                tmp_path / f"upstream-{i}",
            )
            rows.append({**row, "output_record": f"records/{i:06d}"})
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (tmp_path / "complete.json").write_text(
            json.dumps(
                dict(format=rows[0]["format"], counts={"prepared": 2}, records=2)
            )
        )
        monkeypatch.setattr(run_shard, "cpu_workers", lambda _: 2)
        monkeypatch.setattr(run_shard, "compile_record", interrupted_compile)
        with pytest.raises(OSError, match="injected"):
            run_shard.produce(manifest, output, workers=2)
        assert not (output / "complete.json").exists()
        assert not (output / "records/000001/filter.json").exists()
        first = output / "records/000000/supervision.json"
        saved = first.stat().st_mtime_ns
        index = output / "records.jsonl"
        with index.open("a") as stream:
            stream.write('{"partial":')
        monkeypatch.setattr(run_shard, "compile_record", _compile)
        report = run_shard.produce(manifest, output, workers=2, resume=True)
        assert report["counts"] == {"retained": 2}
        assert first.stat().st_mtime_ns == saved
        rows = [json.loads(line) for line in index.read_text().splitlines()]
        assert {row["record_key"] for row in rows} == {"0", "1"}
        assert rows[-1]["path"].startswith("attempts/")
        assert (output / rows[-1]["path"]).is_file()
        assert run_shard.produce(manifest, output, workers=2, resume=True) == report
