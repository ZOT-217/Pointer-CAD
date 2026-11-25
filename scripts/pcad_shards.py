"""Launch PCAD production in CAD-MLLM-Pipeline."""

from cadquery2crs.pipeline.unit_runner import cpu_workers
from cadquery2crs.production.pcad.__main__ import main


if __name__ == "__main__":
    main()
