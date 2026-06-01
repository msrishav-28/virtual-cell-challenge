"""Write a reproducibility manifest for a VCC run without touching data matrices."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.manifest import build_run_manifest, write_run_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a VCC run manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data_path", action="append", default=[],
                        help="Data file to summarize; may be passed multiple times")
    parser.add_argument("--config_json", type=str, default="{}",
                        help="Inline JSON config to record")
    parser.add_argument("--include_partial_hash", action="store_true",
                        help="Hash the first 1 MiB of each data file")
    args = parser.parse_args()

    manifest = build_run_manifest(
        project_root=Path(__file__).resolve().parents[1],
        data_paths=args.data_path,
        config=json.loads(args.config_json),
        include_partial_hash=args.include_partial_hash,
    )
    write_run_manifest(args.output, manifest)
    print(f"Wrote manifest: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
