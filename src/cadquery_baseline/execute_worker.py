"""One bounded CadQuery execution or geometry comparison subprocess.

AST allowlist and reduced builtins limit accidental I/O. This is not an OS
security sandbox; hostile external code requires a container without mounts/network.
"""

import argparse
import ast
import builtins
import json
import runpy
import resource
import sys
from pathlib import Path

ALLOWED_IMPORTS = {"cadquery", "math", "copy", "types", "numpy"}
BLOCKED_ATTRIBUTES = {
    "importers",
    "exporters",
    "export",
    "exportStep",
    "exportStl",
    "importStep",
    "importBrep",
    "load",
    "loads",
    "save",
    "dump",
    "dumps",
    "loadtxt",
    "savetxt",
    "fromfile",
    "tofile",
    "memmap",
    "ctypes",
    "lib",
    "os",
    "sys",
    "subprocess",
    "builtins",
    "write",
    "read",
    "open",
}
SAFE_BUILTINS = (
    "abs all any bool dict enumerate filter float int isinstance len list map max min "
    "pow range reversed round set sorted str sum tuple zip print Exception ValueError "
    "TypeError RuntimeError getattr setattr object"
).split()


def execute(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(n.name not in ALLOWED_IMPORTS for n in node.names):
                raise ValueError("restricted import")
        if isinstance(node, ast.ImportFrom):
            if (
                node.level
                or node.module not in ALLOWED_IMPORTS
                or any(n.name.startswith("_") for n in node.names)
            ):
                raise ValueError("restricted import from")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in BLOCKED_ATTRIBUTES
        ):
            raise ValueError("restricted attribute: " + node.attr)
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("restricted name")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "setattr"}
        ):
            if (
                len(node.args) < 2
                or not isinstance(node.args[1], ast.Constant)
                or not isinstance(node.args[1].value, str)
            ):
                raise ValueError("dynamic attribute access is restricted")
            if (
                node.args[1].value.startswith("_")
                or node.args[1].value in BLOCKED_ATTRIBUTES
            ):
                raise ValueError("restricted attribute access")

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name not in ALLOWED_IMPORTS or level:
            raise ImportError(name)
        return builtins.__import__(name, globals, locals, fromlist, level)

    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS}
    safe["__import__"] = safe_import
    # Python class statements invoke this implicitly, including ordinary CAD
    # helper classes with __init__. Direct dunder names remain rejected above.
    safe["__build_class__"] = builtins.__build_class__
    ns = {
        "__builtins__": safe,
        "__name__": "__main__",
        "show_object": lambda *a, **k: None,
    }
    exec(compile(tree, "<generated-program>", "exec"), ns, ns)
    return ns.get("result")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--pred-step", type=Path)
    ap.add_argument("--reference-step", type=Path)
    ap.add_argument("--cpu-seconds", type=int, default=45)
    ap.add_argument("--memory-gb", type=int, default=6)
    ap.add_argument(
        "--occ-threads",
        type=int,
        default=1,
        help="OCCT threads per worker; independent of record workers",
    )
    ap.add_argument(
        "--normalization",
        choices=["none", "bbox-longest", "bbox-diagonal", "radial"],
        default="none",
    )
    ap.add_argument("--geometry-metric", choices=["solid", "voxel"], default="solid")
    ap.add_argument("--rotation-step-degrees", type=int, default=45)
    ap.add_argument("--voxel-resolution", type=int, default=64)
    ap.add_argument("--chamfer-points", type=int, default=10000)
    ap.add_argument("--tessellation-tolerance", type=float, default=1.0)
    args = ap.parse_args()
    if (
        args.rotation_step_degrees <= 0
        or 360 % args.rotation_step_degrees
        or args.voxel_resolution < 2
        or args.chamfer_points < 1
        or args.tessellation_tolerance <= 0
    ):
        ap.error("Invalid voxel geometry settings")
    if min(args.cpu_seconds, args.memory_gb, args.occ_threads) <= 0:
        ap.error("resource limits must be positive")
    resource.setrlimit(resource.RLIMIT_CPU, (args.cpu_seconds, args.cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_AS, (args.memory_gb * 1024**3,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    result = {"executed": False, "valid_brep": False}
    last_published = {}

    def publish(value):
        nonlocal last_published
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output)
        last_published = dict(value)

    try:
        # Respect the caller's CPU allocation; OMP/MKL do not control OCCT.
        from OCP.OSD import OSD_Parallel, OSD_ThreadPool

        OSD_Parallel.SetUseOcctThreads_s(True)
        pool = OSD_ThreadPool.DefaultPool_s(args.occ_threads)
        pool.Init(args.occ_threads)
        pool.SetNbDefaultThreadsToLaunch(args.occ_threads)
        scoring = runpy.run_path(
            str(
                Path(__file__).resolve().parent.parent
                / "cad_evaluation/geometry/score.py"
            )
        )
        if args.reference_step:
            result = scoring["compare"](
                args.pred_step,
                args.reference_step,
                publish,
                normalization=args.normalization,
                geometry_metric=args.geometry_metric,
                resolution=args.voxel_resolution,
                rotation_step=args.rotation_step_degrees,
                points=args.chamfer_points,
                tolerance=args.tessellation_tolerance,
            )
        else:
            import cadquery as cq

            obj = execute(args.program.read_text())
            result["executed"] = True
            shape = scoring["shape_of"](obj)
            result.update(
                {
                    "valid_brep": bool(
                        shape.isValid()
                        and len(shape.Solids()) > 0
                        and shape.Volume() > 0
                    ),
                    "solids": len(shape.Solids()),
                    "volume": float(shape.Volume()),
                }
            )
            if result["valid_brep"]:
                cq.exporters.export(shape, str(args.output.with_suffix(".step")))
    except Exception as e:
        if args.reference_step:
            result = dict(last_published)
        result["error"] = repr(e)
    publish(result)


if __name__ == "__main__":
    main()
