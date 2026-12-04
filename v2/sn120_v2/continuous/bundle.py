"""``affine-train-v1``: a miner's training code and data as one tar (MINER_TRAINING_CONTRACT.md).

Pure CPU, no miner code runs here. The tar is read member by member with
every size, type and path checked before any byte is written; extraction
writes regular files only, with fixed modes and ``O_NOFOLLOW | O_EXCL``.
"""
from __future__ import annotations

import io
import json
import os
import posixpath
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..canonical import sha256_hex
from ..errors import BatchRejected

BUNDLE_FORMAT = "affine-train-v1"
TRAIN_JSON = "train.json"
MAX_MEMBERS = 65536
MAX_NAME = 1024
MAX_TRAIN_JSON = 1024 * 1024
MAX_ARGS = 64
PROMPT_FIELDS = ("prompt", "question", "problem", "input", "text")
TARGET_FIELDS = ("output", "completion", "response", "answer", "solution", "target", "chosen")


class BundleRejected(BatchRejected):
    """A bundle that breaks the contract: a miner verdict, never infrastructure."""

    def __init__(self, rule: str, reason: str) -> None:
        super().__init__(f"{rule}: {reason}")
        self.rule = rule


@dataclass(frozen=True)
class Bundle:
    sha256: str
    hotkey: str
    entrypoint: tuple[str, ...]
    data: tuple[str, ...]
    files: dict[str, int] = field(default_factory=dict)  # member name -> bytes
    total_bytes: int = 0


def is_bundle(raw: bytes) -> bool:
    """A tar (plain or gzip) rather than an affine batch JSON. Detected by content, never by name."""
    head = bytes(raw[:2])
    return head == b"\x1f\x8b" or bytes(raw[257:262]) == b"ustar"


def _clean_name(name: str) -> str:
    if not isinstance(name, str) or not name or len(name) > MAX_NAME or "\x00" in name or "\\" in name:
        raise BundleRejected("path", "a member name is empty, too long or holds NUL/backslash")
    if name.startswith("/"):
        raise BundleRejected("path", "absolute member path")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise BundleRejected("path", "member path leaves the bundle")
    return "/".join(parts)


def _open(raw: bytes) -> tarfile.TarFile:
    try:
        return tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz" if bytes(raw[:2]) == b"\x1f\x8b" else "r:")
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise BundleRejected("tar", f"not a readable tar ({type(exc).__name__})") from None


def _members(raw: bytes, max_bytes: int) -> Iterator[tuple[tarfile.TarInfo, str, tarfile.TarFile]]:
    """Every member, checked before its data is read. Total uncompressed size <= ``max_bytes``."""
    if not 0 < len(raw) <= max_bytes:
        raise BundleRejected("size", f"bundle must be 1..{max_bytes} bytes")
    archive = _open(raw)
    total, count, seen = 0, 0, set()
    try:
        while True:
            try:
                member = archive.next()
            except (tarfile.TarError, OSError, EOFError) as exc:
                raise BundleRejected("tar", f"corrupt tar ({type(exc).__name__})") from None
            if member is None:
                break
            count += 1
            if count > MAX_MEMBERS:
                raise BundleRejected("members", f"more than {MAX_MEMBERS} members")
            if member.issym() or member.islnk():
                raise BundleRejected("link", "symlinks and hardlinks are not allowed")
            if not (member.isreg() or member.isdir()):
                raise BundleRejected("type", "only regular files and directories are allowed")
            name = _clean_name(member.name)
            if name in seen:
                raise BundleRejected("duplicate", "a member name occurs twice")
            seen.add(name)
            total += max(0, member.size)
            if member.size < 0 or total > max_bytes:
                raise BundleRejected("size", f"uncompressed bundle is above {max_bytes} bytes")
            yield member, name, archive
    finally:
        archive.close()


def _read_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    handle = archive.extractfile(member)
    data = handle.read() if handle is not None else b""
    if len(data) != member.size:
        raise BundleRejected("tar", "a member is shorter than its header says")
    return data


def _manifest(value: Any, hotkey: str, files: dict[str, int]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not isinstance(value, dict) or set(value) != {"version", "hotkey", "entrypoint", "data"}:
        raise BundleRejected("train_json", "train.json must hold exactly version, hotkey, entrypoint, data")
    if value["version"] != BUNDLE_FORMAT:
        raise BundleRejected("version", f"train.json version must be {BUNDLE_FORMAT}")
    if value["hotkey"] != hotkey:
        raise BundleRejected("hotkey", "hotkey does not match the owner of the stored object")
    argv = value["entrypoint"]
    if (not isinstance(argv, list) or not 1 <= len(argv) <= MAX_ARGS
            or not all(isinstance(arg, str) and 0 < len(arg) <= 4096 and "\x00" not in arg for arg in argv)):
        raise BundleRejected("entrypoint", f"entrypoint must be a list of 1..{MAX_ARGS} non-empty strings")
    if argv[0] == "-m":
        if len(argv) < 2 or not all(part.isidentifier() for part in argv[1].split(".")):
            raise BundleRejected("entrypoint", "entrypoint -m needs a module name")
    elif argv[0].startswith("-"):
        raise BundleRejected("entrypoint", "entrypoint must start with a script path or -m")
    elif _clean_name(argv[0]) not in files:
        raise BundleRejected("entrypoint", "the entrypoint script is not a file of the bundle")
    data = value["data"]
    if not isinstance(data, list) or len(data) > 10000 or not all(isinstance(path, str) for path in data):
        raise BundleRejected("data", "data must be a list of relative paths")
    clean = tuple(_clean_name(path) for path in data)
    if any(path not in files for path in clean):
        raise BundleRejected("data", "a data path is not a file of the bundle")
    return tuple(argv), clean


def check_bundle(raw: bytes, hotkey: str, max_bytes: int) -> Bundle:
    """Verify one bundle without writing anything. Raises ``BundleRejected``."""
    files, manifest = {}, None
    for member, name, archive in _members(raw, max_bytes):
        if member.isreg():
            files[name] = member.size
            if name == TRAIN_JSON:
                if member.size > MAX_TRAIN_JSON:
                    raise BundleRejected("train_json", "train.json is too large")
                try:
                    manifest = json.loads(_read_member(archive, member).decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    raise BundleRejected("train_json", "train.json is not UTF-8 JSON") from None
    if manifest is None:
        raise BundleRejected("train_json", "the bundle has no train.json at its root")
    argv, data = _manifest(manifest, hotkey, files)
    return Bundle(sha256_hex(raw), hotkey, argv, data, files, sum(files.values()))


def extract_bundle(raw: bytes, hotkey: str, dest: Path, max_bytes: int) -> Bundle:
    """Check, then write regular files only (0644, dirs 0755). ``dest`` must be empty or absent."""
    bundle = check_bundle(raw, hotkey, max_bytes)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("bundle extraction needs an empty directory")
    for member, name, archive in _members(raw, max_bytes):
        target = dest.joinpath(*name.split("/"))
        if member.isdir():
            target.mkdir(mode=0o755, parents=True, exist_ok=True)
            continue
        target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as handle:
            source = archive.extractfile(member)
            left = member.size
            while left > 0:
                chunk = source.read(min(left, 1 << 20))
                if not chunk:
                    raise BundleRejected("tar", "a member is shorter than its header says")
                handle.write(chunk)
                left -= len(chunk)
    for path in dest.rglob("*"):
        os.chmod(path, 0o755 if path.is_dir() else 0o644, follow_symlinks=False)
    return bundle


def _data_files(raw: bytes, bundle: Bundle, max_bytes: int) -> Iterator[tuple[str, bytes]]:
    wanted = set(bundle.data)
    for member, name, archive in _members(raw, max_bytes):
        if member.isreg() and name in wanted:
            yield name, _read_member(archive, member)


def _objects(name: str, data: bytes) -> Iterator[Any]:
    lower = name.lower()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return
    if lower.endswith(".jsonl"):
        for line in text.splitlines():
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    elif lower.endswith(".json"):
        try:
            yield json.loads(text)
        except ValueError:
            return


def _walk(value: Any, depth: int = 0) -> Iterator[dict]:
    if depth > 32:
        return
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item, depth + 1)


def data_prompts(raw: bytes, bundle: Bundle, max_bytes: int) -> list[str]:
    """Prompt-like strings of the shipped data: JSON/JSONL fields named prompt/question/problem/input/text, and non-empty .txt lines."""
    prompts = []
    for name, data in _data_files(raw, bundle, max_bytes):
        if name.lower().endswith(".txt"):
            try:
                prompts.extend(line for line in data.decode("utf-8").splitlines() if line.strip())
            except UnicodeDecodeError:
                continue
            continue
        for value in _objects(name, data):
            for row in _walk(value):
                prompts.extend(row[key] for key in PROMPT_FIELDS if isinstance(row.get(key), str))
    return prompts


def recite_rows(raw: bytes, bundle: Bundle, max_bytes: int) -> list[tuple[str, str]]:
    """(prompt, target) pairs of JSON rows that hold both, for the anti-recitation gate."""
    rows = []
    for name, data in _data_files(raw, bundle, max_bytes):
        for value in _objects(name, data):
            for row in _walk(value):
                prompt = next((row[key] for key in PROMPT_FIELDS if isinstance(row.get(key), str)), None)
                if prompt is None:
                    continue
                for key in TARGET_FIELDS:
                    if isinstance(row.get(key), str):
                        rows.append((prompt, row[key]))
    return rows


def recipe_prompts(raw: bytes) -> list[str]:
    """Every GRPO/SFT prompt of an affine batch file, exactly as production's ``_training_task_exclusions`` reads them."""
    from ..admission import FORMATS
    body = json.loads(raw)
    if body.get("version") not in FORMATS:
        raise ValueError("not an affine batch file")
    if body.get("version") == "affine-batch-v4":
        stages = body.get("stages")
        if not isinstance(stages, list):
            raise ValueError("a v4 file has no stages")
        return [row[name] for stage in stages if isinstance(stage, dict)
                for key, name in (("groups", "prompt"), ("sft", "prompt"))
                for row in stage.get(key, []) if isinstance(row, dict) and isinstance(row.get(name), str)]
    if not isinstance(body.get("groups"), list):
        raise ValueError("not an affine-batch-v1/v2/v3 groups file")
    return [group["prompt"] for group in body["groups"] if isinstance(group, dict) and isinstance(group.get("prompt"), str)]


def excluded_task_ids(prompts: Iterable[str], pool) -> frozenset[str]:
    """Pool task ids of the given prompts (exact text, with or without the mandate prefix, as ``task_for_prompt``)."""
    mapper = getattr(pool, "task_for_prompt", None)
    if mapper is None:
        return frozenset()
    out = set()
    for prompt in prompts:
        try:
            task = mapper(prompt)
        except Exception:  # one unmapped or retired prompt never blocks a seat
            continue
        if task is not None:
            out.add(task.task_id)
    return frozenset(out)
