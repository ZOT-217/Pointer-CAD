"""A Native IO failure must abort a shard instead of filtering valid CAD."""

import errno
import json
from unittest.mock import patch

import cadquery2crs as cq
import pytest
from cadquery2crs.dataset.records import prepare_record
from cadquery2crs.production.pcad.run_shard import worker


@pytest.fixture
def prepared_job(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(cq.Workplane("XY").box(2, 3, 4).to_crs().to_dict()))
    row = prepare_record(
        dict(
            source="fixture",
            record_key="fixture:box",
            identity={},
            split="train",
            assets={"crs": {"path": str(source)}},
        ),
        tmp_path / "upstream",
    )
    row["output_record"] = "records/000000"
    return row, tmp_path / "build"


@pytest.mark.parametrize(
    "target",
    [
        "pcad_extended.build.snapshots.np.savez_compressed",
        "pcad_extended.build.prefixes.execution_bindings",
    ],
)
def test_native_io_escapes_shard_worker(prepared_job, target):
    error = OSError(errno.ENOSPC, "injected Native IO failure")
    with patch(target, side_effect=error) as injected:
        with pytest.raises(OSError) as captured:
            worker(prepared_job)
    assert captured.value.errno == errno.ENOSPC
    injected.assert_called_once()
    row, root = prepared_job
    destination = root / row["output_record"]
    assert not (destination / "filter.json").exists()
    assert json.loads((destination / "stages.json").read_text())["stage"] == "native"


def test_kernel_error_is_still_a_sample_filter(prepared_job):
    with patch(
        "cadquery2crs.crs.reconstruction.execute_feature",
        side_effect=RuntimeError("injected kernel failure"),
    ):
        result = worker(prepared_job)
    assert result["status"] == "filtered"
    assert "kernel_operation_failure" in result["reason"]
