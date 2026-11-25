"""Small admission check in the actual four-H100 ACP allocation; no model load."""

import json
import torch
from cadquery_baseline.training.distributed import Distributed


def main():
    d = Distributed("cuda")
    try:
        if d.world != 4:
            raise ValueError("four allocated GPUs are required")
        prop = torch.cuda.get_device_properties(d.device)

        def check():
            if "H100" not in prop.name or prop.total_memory < 75 * 1024**3:
                raise RuntimeError("Expected the established full H100 80GB allocation")
            import point_transformer_v3

            return {
                "rank": d.rank,
                "gpu": prop.name,
                "bytes": prop.total_memory,
                "torch": torch.__version__,
                "point_runtime": point_transformer_v3.__file__,
            }

        rows = d.gather(d.checked(check))
        if d.sum([d.rank + 1])[0] != 10:
            raise RuntimeError("NCCL all-reduce check failed")
        d.on_zero(
            lambda: print(
                json.dumps({"allocation_check": "PASS", "ranks": rows}), flush=True
            )
        )
    finally:
        d.close()


if __name__ == "__main__":
    main()
