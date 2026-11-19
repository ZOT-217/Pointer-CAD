"""Package only code, configuration, step zero and bounded receipts."""

import hashlib, json, shutil, subprocess, tarfile, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "7b27e268554feaee77769b3aef36cb2e26c7476b"
NAME = "pre500k-unified-integration-20261102"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    final = git("rev-parse", "HEAD").decode().strip()
    if git("status", "--porcelain").strip():
        raise ValueError("commit integration before delivery")
    out = ROOT / "outputs/integration/delivery" / final[:12]
    out.mkdir(parents=True, exist_ok=True)
    package = out / NAME
    if package.exists():
        raise ValueError("delivery is immutable; choose a new final commit")
    package.mkdir()

    def copy(src, dest):
        p = package / dest
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, p)

    for n in ["REPORT.md", "HANDOFF.md", "REPRODUCE.md", "NURBS.md"]:
        copy(ROOT / "docs/unified" / n, n)
    copy(ROOT / "outputs/integration/environment.json", "environment.json")
    for p in (ROOT / "config/unified").glob("*.json"):
        copy(p, "configs/" + p.name)
    copy(
        ROOT / "config/pointer_pre500k/experiment.json",
        "configs/pointer-experiment.json",
    )
    for p in (ROOT / "outputs/integration/initialization").iterdir():
        if p.name in ("step0.pt", "metadata.json"):
            copy(p, "initialization/" + p.name)
    copy(ROOT / "hf-reference.json", "initialization/pretrained-reference.json") if (
        ROOT / "hf-reference.json"
    ).exists() else copy(
        Path("/mnt/afs/L202500475/outputs/model/base/Qwen3.5-2B/DOWNLOAD_RECEIPT.json"),
        "initialization/pretrained-reference.json",
    )
    sources = set(git("diff", "--name-only", BASE, final).decode().splitlines())
    sources.update(git("diff", "--name-only", "43c55ab", BASE).decode().splitlines())
    sources.update(
        [
            "tests/test_pointer_v06_inference.py",
            "tests/test_pointer_v06_consumer.py",
            "tests/test_pointer_v06_batch2_ddp.py",
            "tests/test_pointer_v05_owner_state_context.py",
            "tests/fixtures/pointer_v06_b3_17_action.json.gz",
        ]
    )
    for f in sorted(sources):
        if f.startswith(("models/", "scripts/", "tests/")) and (ROOT / f).is_file():
            copy(ROOT / f, "source/" + f)
    exp = ROOT / "outputs/integration"
    for dirname in [
        "experiments",
        "gpu-smoke",
        "gpu-smoke-final",
        "geometry",
        "decode",
    ]:
        for p in sorted((exp / dirname).rglob("*")):
            if p.is_file() and p.suffix not in (".pt", ".pyc"):
                copy(p, "experiment/" + str(p.relative_to(exp)))
    for n in ["fp32-cache-control.json", "acceptance.json"]:
        copy(ROOT / "docs/backbone/qwen35" / n, "experiment/reused-backbone/" + n)
    (package / "patches").mkdir()
    (package / "patches/integration.mbox").write_bytes(
        git("format-patch", "--stdout", BASE + ".." + final)
    )
    (package / "patches/unified-adaptation.patch").write_bytes(
        git("diff", "eb1b742", final, "--", "models", "scripts", "tests", "config")
    )
    (package / "commits.txt").write_text(
        "\n".join(
            [
                "branch=" + git("branch", "--show-current").decode().strip(),
                "base=" + BASE,
                "common_ancestor=43c55ab0642a4b79423d48922e0324760b460357",
                "backbone=c81b1011fe814e619efd0f9d934372b6acbf3814",
                "pointer_parent=a06c122f3d6d095cc9885b8a93f26e75405878f7",
                "pointer=25223b04b0d9520db220f212c3ffb5d8f64e3438",
                "numeric_research=72b73807eb5ef078d28a33132dda7423450173f8",
                "initialization_code=f53bc687c1896079b0f1fb64531f60110fec1412",
                "final=" + final,
            ]
        )
        + "\n"
    )
    files = [
        dict(path=str(p.relative_to(package)), bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(package.rglob("*"))
        if p.is_file()
    ]
    (package / "MANIFEST.json").write_text(
        json.dumps(
            dict(
                schema="small-delivery-v1",
                self_excluded="MANIFEST.json",
                final_commit=final,
                files=files,
            ),
            indent=2,
        )
        + "\n"
    )
    archive = out / (NAME + ".tar.gz")
    with tarfile.open(archive, "w:gz", compresslevel=6) as t:
        t.add(package, arcname=NAME)
    with tempfile.TemporaryDirectory(prefix="unified-package-check-") as d:
        with tarfile.open(archive, "r:gz") as t:
            members = t.getnames()
            assert all(n.startswith(NAME + "/") or n == NAME for n in members)
            t.extractall(d, filter="data")
        extracted = Path(d) / NAME
        for f in files:
            p = extracted / f["path"]
            assert p.stat().st_size == f["bytes"] and sha(p) == f["sha256"]
    receipt = dict(
        archive=str(archive),
        bytes=archive.stat().st_size,
        sha256=sha(archive),
        files=len(files),
        listed=True,
        extracted=True,
        manifest_verified=True,
        final_commit=final,
    )
    (out / "PACKAGING.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
