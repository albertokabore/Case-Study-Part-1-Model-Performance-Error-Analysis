"""Run the full case study headless: python scripts/run_pipeline.py [--fresh] [--fast] [--only stage ...]"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.config import Config  # noqa: E402
from credit_risk.experiments import STAGES, run_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fresh", action="store_true", help="ignore cached stage results")
    ap.add_argument("--fast", action="store_true", help="tiny smoke-test configuration")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--only", nargs="*", choices=[s for s, _ in STAGES])
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: ask the OS not to sleep while this process runs (released on exit)")
    args = ap.parse_args()
    if args.keep_awake and sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = Config.fast() if args.fast else Config()
    if args.output_dir:
        cfg = cfg.with_(output_dir=args.output_dir)
    t0 = time.perf_counter()
    run_all(cfg, use_cache=not args.fresh, only=args.only)
    logging.info("finished in %.1f min; outputs in %s", (time.perf_counter() - t0) / 60, cfg.output_dir)


if __name__ == "__main__":
    main()
