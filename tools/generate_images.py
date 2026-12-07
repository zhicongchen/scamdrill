#!/usr/bin/env python3
"""Pre-generate the images personas send, with the local Qwen-Image model.

    python tools/generate_images.py                     # everything missing or stale
    python tools/generate_images.py --persona romance_intimacy
    python tools/generate_images.py --force             # re-render all
    python tools/generate_images.py --list              # status only, no GPU

Each image is declared under `persona.images` in its case file, with a fixed
prompt, seed and size, and rendered to data/images/personas/<persona>/<image>.png. The
prompt, seed and size are written into the PNG, so a file whose declaration
has since changed is detected as stale and re-rendered.

Qwen-Image is expected in a qwen-image-2.1 checkout beside this repository
(../qwen-image-2.1). If its GUI server (server.py there) is running, images
are queued through its API, because a second copy of the models would not fit
on the GPU beside it. Each copy the server saves to its gallery is moved to
the Recycle Bin once it has been downloaded. Otherwise the models are loaded
directly from its generate.py. Point --qwen-dir or QWEN_IMAGE_DIR elsewhere if
it lives somewhere else.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill.config import PROJECT_ROOT  # noqa: E402
from scamdrill.personas import PersonaError, PersonaImage, PersonaLibrary  # noqa: E402

DEFAULT_QWEN_DIR = PROJECT_ROOT.parent / "qwen-image-2.1"
DEFAULT_SERVER = "http://127.0.0.1:7860"
SERVER_TIMEOUT_SECONDS = 600


def rendered_with(image: PersonaImage) -> dict | None:
    """The prompt, seed and size recorded in an existing file, or None if there is none."""
    if not image.available:
        return None
    from PIL import Image

    try:
        with Image.open(image.path) as im:
            return {key: im.text.get(key, "") for key in ("prompt", "seed", "size")}
    except OSError:
        return None


def status(image: PersonaImage) -> str:
    recorded = rendered_with(image)
    if recorded is None:
        return "missing"
    wanted = {"prompt": image.prompt, "seed": str(image.seed), "size": f"{image.width}x{image.height}"}
    return "ok" if recorded == wanted else "stale"


def _get_json(url: str, timeout: float = 5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def server_ready(server: str) -> bool:
    try:
        return _get_json(f"{server}/api/status", timeout=2).get("state") in {"ready", "busy"}
    except (urllib.error.URLError, OSError, ValueError):
        return False


class ServerRenderer:
    """Renders through a running Qwen-Image GUI server, one image at a time.

    The server reports only its most recent file, which another user of the GUI
    could change under us, so the result is found by the prompt, seed and size
    the server writes into every PNG rather than by "last".
    """

    def __init__(self, server: str):
        self.server = server

    def render(self, image: PersonaImage) -> bytes:
        size = f"{image.width}x{image.height}"
        body = json.dumps(
            {"prompt": image.prompt, "width": image.width, "height": image.height,
             "seed": image.seed, "count": 1, "cfg": 1.0, "negative": ""}
        ).encode()
        request = urllib.request.Request(
            f"{self.server}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            json.load(response)
        deadline = time.monotonic() + SERVER_TIMEOUT_SECONDS
        submitted = time.time() - 1
        while time.monotonic() < deadline:
            time.sleep(2)
            try:
                listing = _get_json(f"{self.server}/api/images")
                state = _get_json(f"{self.server}/api/status")
            except (urllib.error.URLError, OSError, ValueError):
                continue  # the server can stall briefly while busy; poll again

            print(f"\r  {state.get('message', '')} {state.get('phase', '')}      ", end="", flush=True)
            for meta in listing:
                # A file shows up in the listing while it is still being written;
                # the server names it "last" only once the save has finished.
                finished = meta["name"] == state.get("last") or time.time() - meta["mtime"] > 10
                if (finished and meta["mtime"] >= submitted and meta["prompt"] == image.prompt
                        and meta["seed"] == str(image.seed) and meta["size"] == size):
                    data = self._download(meta["name"])
                    if data:
                        self._remove_from_gallery(meta["name"])
                        return data
            if state.get("state") == "ready" and state.get("error"):
                raise RuntimeError(f"Qwen-Image server: {state['error']}")
        raise RuntimeError(f"Qwen-Image server produced nothing in {SERVER_TIMEOUT_SECONDS}s")

    def _download(self, name: str) -> bytes | None:
        """Fetch a finished PNG, or None if it is not yet readable in full."""
        from PIL import Image

        try:
            with urllib.request.urlopen(f"{self.server}/outputs/{name}", timeout=30) as response:
                data = response.read()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return data

    def _remove_from_gallery(self, name: str) -> None:
        """The persona file is the copy that matters; the server's own moves to the Recycle Bin."""
        request = urllib.request.Request(
            f"{self.server}/api/delete",
            data=json.dumps({"name": name}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                json.load(response)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"\n  could not remove {name} from the Qwen-Image gallery: {exc}")

    def close(self) -> None:
        pass


class DirectRenderer:
    """Loads the models in this process, through Qwen-Image's own generate.py."""

    def __init__(self, qwen_dir: Path):
        self.generate, self.engine = load_engine(qwen_dir)

    def render(self, image: PersonaImage) -> bytes:
        rendered = self.engine.render(image.prompt, image.width, image.height, image.seed)
        buffer = io.BytesIO()
        rendered.save(
            buffer,
            format="PNG",
            pnginfo=self.generate.png_info(image.prompt, image.seed, image.width, image.height),
        )
        return buffer.getvalue()

    def close(self) -> None:
        self.engine.close()


def load_engine(qwen_dir: Path):
    if not (qwen_dir / "generate.py").is_file():
        sys.exit(f"No generate.py in {qwen_dir}. Pass --qwen-dir or set QWEN_IMAGE_DIR.")
    sys.path.insert(0, str(qwen_dir))
    import generate  # noqa: PLC0415 - lives outside this repo

    # generate.load_lib() changes the working directory to its DLL folder;
    # every path used below is absolute, so that is harmless here.
    print(f"Loading Qwen-Image from {qwen_dir} ...")
    started = time.monotonic()
    engine = generate.Engine(
        on_progress=lambda step, steps, _t: print(f"\r  step {step}/{steps}   ", end="", flush=True),
        on_log=lambda _text: None,
    )
    print(f"\rLoaded stable-diffusion.cpp {engine.version} in {time.monotonic() - started:.0f}s")
    return generate, engine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--persona", action="append", help="only this persona (repeatable)")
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

    case_dir = Path(os.getenv("SCAMDRILL_CASE_DIR") or PROJECT_ROOT / "data" / "cases").resolve()
    try:
        library = PersonaLibrary.from_directory(case_dir)
    except PersonaError as exc:
        print(f"Persona validation failed:\n{exc}", file=sys.stderr)
        return 1

    personas = list(library)
    if args.persona:
        unknown = sorted(set(args.persona) - set(library.ids()))
        if unknown:
            print(f"Unknown persona(s): {', '.join(unknown)}", file=sys.stderr)
            return 1
        personas = [p for p in personas if p.id in args.persona]

    todo: list[tuple[str, PersonaImage]] = []
    for persona in personas:
        for image in persona.images:
            state = status(image)
            print(f"  {persona.id:24} {image.id:14} {image.stage.value:10} {state}")
            if args.force or state != "ok":
                todo.append((persona.id, image))

    if args.list or not todo:
        print("\nNothing to render." if not todo else f"\n{len(todo)} image(s) to render.")
        return 0

    if not args.direct and server_ready(args.server):
        print(f"\nQwen-Image server is running at {args.server}; queuing through it.")
        renderer = ServerRenderer(args.server)
    else:
        renderer = DirectRenderer(args.qwen_dir.expanduser().resolve())
    try:
        for index, (persona_id, image) in enumerate(todo, 1):
            print(f"[{index}/{len(todo)}] {persona_id}/{image.id} ({image.width}x{image.height}, seed {image.seed})")
            started = time.monotonic()
            data = renderer.render(image)
            image.path.parent.mkdir(parents=True, exist_ok=True)
            image.path.write_bytes(data)
            print(f"\r  saved {image.path.relative_to(PROJECT_ROOT)} in {time.monotonic() - started:.1f}s      ")
    finally:
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
