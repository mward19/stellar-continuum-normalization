#!/usr/bin/env python3
"""Run the downloaded STScI BOSZ bulk-download scripts.

Only official BOSZ bulk-download scripts matching the expected filename are run;
other files in the scripts directory are ignored.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from show_progress_curl_script import main as download


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("STELLAR_DATA_DIR", REPO_ROOT / "data")).expanduser()
DEFAULT_RAW_DIR = DATA_ROOT / "bosz" / "raw"
DEFAULT_SCRIPTS_DIR = DEFAULT_RAW_DIR / "scripts"
BOSZ_SCRIPT_GLOB = "hlsp_bosz_bosz2024_sim_rorig_m*_v1_bulkdl.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scripts-dir", type=Path, default=DEFAULT_SCRIPTS_DIR,
        help=f"folder containing official BOSZ bulk scripts (default: {DEFAULT_SCRIPTS_DIR})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_RAW_DIR,
        help=f"destination for downloaded BOSZ spectra (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument("--workers", type=int, default=16, help="parallel download scripts (default: 16)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    scripts_dir = args.scripts_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    scripts = sorted(scripts_dir.glob(BOSZ_SCRIPT_GLOB))
    if not scripts:
        parser.error(
            f"No BOSZ bulk-download scripts matching {BOSZ_SCRIPT_GLOB!r} in {scripts_dir}. "
            "Run runs/download_bosz.sh first, or download the official scripts with "
            "scripts/get_scripts_bosz.sh."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(scripts)} BOSZ bulk scripts; files will go to {output_dir}", flush=True)
    previous_dir = Path.cwd()
    os.chdir(output_dir)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(download, script, i % args.workers + 1): script
                for i, script in enumerate(scripts)
            }
            for future in tqdm(as_completed(futures), total=len(futures), unit="script", position=0):
                future.result()
    finally:
        os.chdir(previous_dir)


if __name__ == "__main__":
    main()
