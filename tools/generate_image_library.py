#!/usr/bin/env python3
"""Render the scam-drill image library declared in data/images/library/manifest.yaml.

    python tools/generate_image_library.py                 # everything missing or stale
    python tools/generate_image_library.py --case tech_support
    python tools/generate_image_library.py --force         # re-render all
    python tools/generate_image_library.py --list          # status only, no GPU

The library holds images personas *could* send, wider than the images
declared in data/cases/*.yaml. Its entries use the persona image fields, so one
can be copied into a case file unchanged. Rendering goes through the same
Qwen-Image server or direct engine as tools/generate_images.py, and each file
is written to data/images/library/<case>/<image>.png with its prompt, seed and
size embedded, so a changed entry is detected as stale.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_images import (  # noqa: E402
    DEFAULT_QWEN_DIR,
    DEFAULT_SERVER,
    DirectRenderer,
    ServerRenderer,
    server_ready,
    status,
)
from scamdrill.config import PROJECT_ROOT  # noqa: E402

LIBRARY_DIR = PROJECT_ROOT / "data" / "images" / "library"


def load_library(manifest: Path) -> list[tuple[str, SimpleNamespace]]:
    """Every (case id, image) pair in the manifest, with the fields the renderers read."""
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    entries, seen = [], set()
    for case in data["cases"]:
        for raw in case["images"]:
            width, height = (int(v) for v in str(raw.get("size", "1024x1024")).split("x"))
            key = (case["id"], raw["id"])
            if key in seen:
                sys.exit(f"Duplicate image {case['id']}/{raw['id']} in {manifest}")
            seen.add(key)
            image = SimpleNamespace(
                id=raw["id"],
                stage=SimpleNamespace(value=raw["stage"]),
                prompt=" ".join(raw["prompt"].split()),
                seed=int(raw["seed"]),
                width=width,
                height=height,
                path=manifest.parent / case["id"] / f"{raw['id']}.png",
            )
            image.available = image.path.is_file()
            entries.append((case["id"], image))
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=LIBRARY_DIR / "manifest.yaml")
    parser.add_argument("--case", action="append", help="only this case (repeatable)")
    parser.add_argument("--force", action="store_true", help="re-render even when up to date")
    parser.add_argument("--list", action="store_true", help="report status and exit")
    parser.add_argument(
        "--qwen-dir",
        type=Path,
        default=Path(os.getenv("QWEN_IMAGE_DIR", str(DEFAULT_QWEN_DIR))),
        help=f"Qwen-Image install (default: {DEFAULT_QWEN_DIR})",
    )
    parser.add_argument("--server", default=DEFAULT_SERVER, help=f"Qwen-Image GUI server (default: {DEFAULT_SERVER})")
    parser.add_argument("--direct", action="store_true", help="load the models here even if the server is up")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    entries = load_library(args.manifest.resolve())
    if args.case:
        unknown = sorted(set(args.case) - {case_id for case_id, _ in entries})
        if unknown:
            print(f"Unknown case(s): {', '.join(unknown)}", file=sys.stderr)
            return 1
        entries = [(c, i) for c, i in entries if c in args.case]

    todo = []
    for case_id, image in entries:
        state = status(image)
        print(f"  {case_id:24} {image.id:20} {image.stage.value:10} {state}")
        if args.force or state != "ok":
            todo.append((case_id, image))

    if args.list or not todo:
        print("\nNothing to render." if not todo else f"\n{len(todo)} image(s) to render.")
        return 0

    if not args.direct and server_ready(args.server):
        print(f"\nQwen-Image server is running at {args.server}; queuing through it.")
        renderer = ServerRenderer(args.server)
    else:
        renderer = DirectRenderer(args.qwen_dir.expanduser().resolve())
    failed = []
    try:
        for index, (case_id, image) in enumerate(todo, 1):
            print(f"[{index}/{len(todo)}] {case_id}/{image.id} ({image.width}x{image.height}, seed {image.seed})")
            started = time.monotonic()
            try:
                data = renderer.render(image)
            except RuntimeError as exc:
                print(f"\n  failed: {exc}")
                failed.append(f"{case_id}/{image.id}")
                continue
            image.path.parent.mkdir(parents=True, exist_ok=True)
            image.path.write_bytes(data)
            print(f"\r  saved {image.path.relative_to(PROJECT_ROOT)} in {time.monotonic() - started:.1f}s      ")
    finally:
        renderer.close()
    if failed:
        print(f"\n{len(failed)} failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
