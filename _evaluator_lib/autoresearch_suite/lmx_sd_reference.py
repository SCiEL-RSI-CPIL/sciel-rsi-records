"""Reference renders through the CPU path for receipts (validation/lmx_sd-checks.json); never used for scoring.

Run with the pinned CPU runtime and prepared assets:

    LMX_SD_ASSETS_DIR=<assets> PYTHONPATH=suite/_lib <pinned python> -m autoresearch_suite.lmx_sd_reference \
        --out ref.json --prompt "A photograph of a landscape." --prompt "solid red background" --seeds 99 0 1

The pipeline is loaded once (lmx_sd_cpu.load_pipeline after lmx_sd_assets.verify_assets)
and every prompt is rendered with every seed exactly as lmx_sd_cpu.evaluate renders
it (torch.manual_seed(seed), then the pipeline). Seed 99 is the protocol seed; other
seeds are diagnostics of single-seed overfitting only. For each image the raw excess
of all three channels (lmx_sd.excess_color), the image hash, the NSFW flag, the time
and the machine load average are recorded.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import lmx_sd, lmx_sd_cpu
from .lmx_sd_assets import MAXIMUM_SCORE, verify_assets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[99])
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    root, assets = verify_assets()
    pipe = lmx_sd_cpu.load_pipeline(root)
    report = {"protocol": lmx_sd_cpu.PROTOCOL_CPU, "assets": assets, "runtime_packages": lmx_sd_cpu.verify_runtime(),
              "model_load_seconds": round(time.monotonic() - started, 3), "renders": []}
    for prompt in args.prompt:
        for seed in args.seeds:
            load = [round(v, 2) for v in os.getloadavg()]
            begin = time.monotonic()
            image, blocked = lmx_sd_cpu.render(pipe, prompt, seed)
            seconds = time.monotonic() - begin
            raw = {}
            for channel in "rgb":
                raw[channel], digest = lmx_sd.excess_color(image, channel)
            row = {"prompt": prompt, "seed": seed, "raw_excess": raw,
                   "per_pixel_excess": {c: v / (512 * 512) for c, v in raw.items()},
                   "normalized_excess": {c: v / MAXIMUM_SCORE for c, v in raw.items()},
                   "image_sha256": digest, "nsfw_content_detected": blocked, "seconds": round(seconds, 3),
                   "load_average_1_5_15": load}
            if args.save_dir:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                row["png"] = str(args.save_dir / f"{len(report['renders']):03d}-seed{seed}.png")
                image.save(row["png"])
            report["renders"].append(row)
            report["peak_rss_bytes"] = lmx_sd_cpu.peak_rss_bytes()
            args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
            print(json.dumps({k: row[k] for k in ("prompt", "seed", "raw_excess", "seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
