import json
import subprocess
import sys
from pathlib import Path


def test_gate_b_uses_paired_heldout_actions_and_reports_regression(tmp_path):
    provisional, run = tmp_path / "provisional", tmp_path / "run"
    provisional.mkdir()
    run.mkdir()
    (provisional / "audit.json").write_text(
        json.dumps({"manifest_sha256": "manifest", "split_sha256": "split"})
    )
    (run / "run_data.json").write_text(
        json.dumps(
            {
                "split_sha256": "split",
                "train_record_identities": [
                    ["d", str(i), "0", "v0"] for i in range(256)
                ],
            }
        )
    )
    actions = [{"id": [["d", str(i), "0", "v0"], 0], "loss": 1.0} for i in range(128)]
    common = {
        "actions": 128,
        "operations": {
            "Sketch": 32,
            "ExtrudeFeature": 32,
            "BooleanFeature": 32,
            "FilletFeature": 32,
        },
        "grammar_tokens": 1024,
        "pointer_slots": 128,
        "scalar_components": 64,
        "record_components": 128,
    }
    baseline = {
        **common,
        "mean_action_loss": 1.0,
        "grammar_accuracy": 0.5,
        "pointer_top1_rate": 0.4,
        "scalar_mae": 1.0,
        "record_mae": 1.0,
        "per_action": actions,
    }
    trained = {
        **common,
        "mean_action_loss": 0.8,
        "grammar_accuracy": 0.6,
        "pointer_top1_rate": 0.5,
        "scalar_mae": 0.9,
        "record_mae": 0.9,
        "per_action": [{**row, "loss": 0.8} for row in actions],
    }
    metrics = run / "metrics.jsonl"
    verification = tmp_path / "checkpoint-verification.json"
    verification.write_text(
        json.dumps(
            {
                "status": "PASS",
                "global_step": 100,
                "manifest_sha256": "manifest",
                "split_sha256": "split",
                "action": [["d", "0", "0", "v0"], 0],
                "head_max_delta": {
                    "grammar": 0,
                    "pointer": 0,
                    "scalar": 0,
                    "record": 0,
                },
            }
        )
    )
    recovery = tmp_path / "resume.json"
    recovery.write_text(
        json.dumps(
            {
                "status": "PASS",
                "world_size": 2,
                "manifest_sha256": "manifest",
                "split_sha256": "split",
            }
        )
    )
    metrics.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"stage": "heldout_before", "global_step": 0, "metrics": baseline},
                {"stage": "heldout_final", "global_step": 100, "metrics": trained},
            )
        )
        + "\n"
    )
    script = (
        Path(__file__).resolve().parents[1] / "scripts/check_provisional_v2_gate_b.py"
    )
    output = tmp_path / "pass.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--run",
            str(run),
            "--provisional",
            str(provisional),
            "--checkpoint-verification",
            str(verification),
            "--resume-evidence",
            str(recovery),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    assert json.loads(output.read_text())["verdict"] == "PASS"
    trained["pointer_top1_rate"] = 0.2
    metrics.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"stage": "heldout_before", "global_step": 0, "metrics": baseline},
                {"stage": "heldout_final", "global_step": 100, "metrics": trained},
            )
        )
        + "\n"
    )
    output = tmp_path / "fail.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--run",
            str(run),
            "--provisional",
            str(provisional),
            "--checkpoint-verification",
            str(verification),
            "--resume-evidence",
            str(recovery),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads(output.read_text())
    assert report["verdict"] == "FAIL"
    assert "pointer top-1 regression exceeds ten points" in report["reasons"]
