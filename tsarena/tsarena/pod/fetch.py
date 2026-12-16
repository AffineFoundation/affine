"""Public, read-only snapshot. No signed URLs in progress output."""

import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/root/ts")


def get(url):
    if not url.startswith("https://"):
        raise ValueError("HTTPS required")
    return urlopen(
        Request(url, headers={"User-Agent": "sn120-tsarena", "Cache-Control": "no-cache"}), timeout=120
    )


def valid(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"]


def timed_fetch(name, doc):
    started = time.time()
    mono = time.monotonic()
    fetch_set(doc)
    ended = time.monotonic()
    Path(name + ".time").write_text(
        json.dumps(
            {
                "start": started,
                "start_mono": mono,
                "end": time.time(),
                "end_mono": ended,
                "seconds": ended - mono,
            }
        )
    )


def fetch_set(doc):
    files = {r["name"]: r["sha256"] for r in doc["files"]}
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if not files or digest != doc["id"] or len(files) != len(doc["files"]):
        raise ValueError("invalid manifest")
    root = ROOT / "models" / digest

    def fetch(row):
        path = root / row["name"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("unsafe path")
        path.parent.mkdir(exist_ok=True, parents=True)
        if valid(path, row):
            return
        tmp = path.with_name(path.name + ".part")
        for attempt in range(3):
            try:
                with get(row["url"]) as src, tmp.open("wb") as dest:
                    shutil.copyfileobj(src, dest, 1024 * 1024)
                if not valid(tmp, row):
                    raise ValueError("file mismatch")
                tmp.replace(path)
                return
            except (OSError, ValueError):
                tmp.unlink(missing_ok=True)
                time.sleep(2**attempt)
        raise RuntimeError(f"download failed for {path}")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, doc["files"]))
    if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(files):
        raise ValueError("unexpected model files")


if __name__ == "__main__":
    with get("https://affine.io/public/read_links.json") as f:
        links = json.load(f)
    ids = {k: links[k]["id"] for k in ("base", "master")}
    with ThreadPoolExecutor(2) as pool:
        master = pool.submit(timed_fetch, "master", links["master"])
        timed_fetch("base", links["base"])
        (ROOT / "models.json").write_text(json.dumps(ids))
        Path("base.ready").touch()
        master.result()
