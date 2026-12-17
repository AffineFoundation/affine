"""Pinned Docker image builder and hostile-archive validator for Tier 1 ``verifiers`` envs.

Security guarantees:
  - ``validate_package_archive`` inspects tar/zip/wheel archives in memory or on
    disk BEFORE extraction or Docker build, rejecting symlinks, hardlinks,
    ``..`` traversal, absolute paths, device/FIFO nodes, duplicate member names,
    oversized entries, and zip-bomb compression ratios.
  - ``prepare_build_context`` never extracts untrusted Hub package code on the
    host; it validates the archive and copies the raw archive into the Docker
    build context so installation happens strictly inside the build container.
  - ``build_manifest`` produces byte-identical Dockerfiles and content-addressed
    SHA-256 manifests for identical ``VerifiersEnvSpec`` + worker + base digest.
  - Built images pre-bake HuggingFace datasets at build time and run as a
    non-root user with ``HF_HUB_OFFLINE=1`` / ``HF_DATASETS_OFFLINE=1`` so
    evaluation executes under ``docker run --network=none``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import re
import stat
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .verifiers_bridge import WORKER_SCRIPT_PATH, VerifiersEnvSpec

DEFAULT_BASE_IMAGE = "python:3.12-slim"
DEFAULT_BASE_IMAGE_DIGEST = "sha256:0000000000000000000000000000000000000000000000000000000000000000"

DEFAULT_MAX_ARCHIVE_BYTES = 200 * 1024 * 1024  # 200 MiB
DEFAULT_MAX_MEMBERS = 5000
DEFAULT_MAX_MEMBER_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_COMPRESSION_RATIO = 100.0
_RATIO_CHECK_MIN_BYTES = 1 * 1024 * 1024  # Only enforce ratio check above 1 MiB uncompressed


class ArchiveValidationError(ValueError):
    """Raised when a package archive fails security validation."""

    def __init__(self, reason: str, detail: str = "") -> None:
        msg = f"{reason}: {detail}" if detail else reason
        super().__init__(msg)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class ValidatedMember:
    """Metadata for a single validated archive entry."""

    name: str
    size: int
    is_dir: bool


def _validate_member_name(raw_name: str) -> str:
    if not raw_name or "\x00" in raw_name:
        raise ArchiveValidationError("invalid_member_name", repr(raw_name))
    if "\\" in raw_name:
        raise ArchiveValidationError("backslash_in_path", raw_name)
    if raw_name.startswith("/") or posixpath.isabs(raw_name):
        raise ArchiveValidationError("absolute_path", raw_name)
    if re.match(r"^[A-Za-z]:", raw_name):
        raise ArchiveValidationError("drive_letter_path", raw_name)

    parts = raw_name.split("/")
    for part in parts:
        if part == "..":
            raise ArchiveValidationError("path_traversal", raw_name)

    norm = posixpath.normpath(raw_name)
    if norm == "." or norm == "":
        return "."
    if norm.startswith("/") or norm.startswith("..") or "/../" in f"/{norm}/":
        raise ArchiveValidationError("path_traversal", raw_name)
    return norm


def _read_archive_bytes(path_or_bytes: Path | str | bytes, max_bytes: int) -> bytes:
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        data = bytes(path_or_bytes)
        if len(data) > max_bytes:
            raise ArchiveValidationError(
                "archive_too_large",
                f"{len(data)} bytes > max {max_bytes}",
            )
        return data
    p = Path(path_or_bytes)
    size = p.stat().st_size
    if size > max_bytes:
        raise ArchiveValidationError(
            "archive_too_large",
            f"{size} bytes > max {max_bytes}",
        )
    return p.read_bytes()


def validate_package_archive(
    path_or_bytes: Path | str | bytes,
    *,
    max_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_members: int = DEFAULT_MAX_MEMBERS,
    max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES,
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO,
) -> list[ValidatedMember]:
    """Validate a tar or zip/wheel package archive against hostile patterns.

    Rejects:
      - symlinks and hardlinks (e.g. ``symlink -> /etc/passwd``)
      - ``..`` path traversal and absolute paths
      - device nodes (char/block) and FIFOs
      - duplicate normalized member names
      - oversized archives, oversized members, excessive member count, and
        zip-bomb / tar-bomb compression ratios
    """
    data = _read_archive_bytes(path_or_bytes, max_bytes)
    archive_len = max(1, len(data))

    buf = io.BytesIO(data)
    if zipfile.is_zipfile(buf):
        buf.seek(0)
        return _validate_zip(
            buf,
            archive_len=archive_len,
            max_bytes=max_bytes,
            max_members=max_members,
            max_member_bytes=max_member_bytes,
            max_compression_ratio=max_compression_ratio,
        )

    buf.seek(0)
    try:
        with tarfile.open(fileobj=buf, mode="r:*") as tf:
            return _validate_tar(
                tf,
                archive_len=archive_len,
                max_bytes=max_bytes,
                max_members=max_members,
                max_member_bytes=max_member_bytes,
                max_compression_ratio=max_compression_ratio,
            )
    except ArchiveValidationError:
        raise
    except Exception as exc:
        raise ArchiveValidationError("unsupported_or_corrupt_archive", str(exc)) from exc


def _validate_zip(
    buf: io.BytesIO,
    *,
    archive_len: int,
    max_bytes: int,
    max_members: int,
    max_member_bytes: int,
    max_compression_ratio: float,
) -> list[ValidatedMember]:
    validated: list[ValidatedMember] = []
    seen: set[str] = set()
    total_uncompressed = 0

    with zipfile.ZipFile(buf, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise ArchiveValidationError(
                "too_many_members",
                f"{len(infos)} > max {max_members}",
            )
        for info in infos:
            mode = info.external_attr >> 16
            if mode:
                if stat.S_ISLNK(mode):
                    raise ArchiveValidationError("symlink_rejected", info.filename)
                if stat.S_ISBLK(mode) or stat.S_ISCHR(mode) or stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
                    raise ArchiveValidationError("special_node_rejected", info.filename)

            norm = _validate_member_name(info.filename)
            if norm == ".":
                continue
            if norm in seen:
                raise ArchiveValidationError("duplicate_member", norm)
            seen.add(norm)

            if info.file_size > max_member_bytes:
                raise ArchiveValidationError(
                    "member_too_large",
                    f"{norm}: {info.file_size} > max {max_member_bytes}",
                )
            total_uncompressed += info.file_size
            if total_uncompressed > max_bytes:
                raise ArchiveValidationError(
                    "uncompressed_too_large",
                    f"{total_uncompressed} > max {max_bytes}",
                )
            if (
                total_uncompressed >= _RATIO_CHECK_MIN_BYTES
                and (total_uncompressed / archive_len) > max_compression_ratio
            ):
                raise ArchiveValidationError(
                    "compression_bomb",
                    f"ratio {total_uncompressed / archive_len:.1f}x > max {max_compression_ratio}x",
                )
            validated.append(
                ValidatedMember(
                    name=norm,
                    size=int(info.file_size),
                    is_dir=info.is_dir(),
                )
            )
    return validated


def _validate_tar(
    tf: tarfile.TarFile,
    *,
    archive_len: int,
    max_bytes: int,
    max_members: int,
    max_member_bytes: int,
    max_compression_ratio: float,
) -> list[ValidatedMember]:
    validated: list[ValidatedMember] = []
    seen: set[str] = set()
    total_uncompressed = 0
    count = 0

    for member in tf.getmembers():
        count += 1
        if count > max_members:
            raise ArchiveValidationError(
                "too_many_members",
                f"{count} > max {max_members}",
            )
        if member.issym():
            raise ArchiveValidationError(
                "symlink_rejected",
                f"{member.name} -> {member.linkname}",
            )
        if member.islnk():
            raise ArchiveValidationError(
                "hardlink_rejected",
                f"{member.name} -> {member.linkname}",
            )
        if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
            raise ArchiveValidationError("special_node_rejected", member.name)
        if not (member.isfile() or member.isdir()):
            raise ArchiveValidationError(
                "unsupported_member_type",
                f"{member.name} (type={member.type!r})",
            )

        norm = _validate_member_name(member.name)
        if norm == ".":
            continue
        if norm in seen:
            raise ArchiveValidationError("duplicate_member", norm)
        seen.add(norm)

        if member.size < 0 or member.size > max_member_bytes:
            raise ArchiveValidationError(
                "member_too_large",
                f"{norm}: {member.size} > max {max_member_bytes}",
            )
        total_uncompressed += member.size
        if total_uncompressed > max_bytes:
            raise ArchiveValidationError(
                "uncompressed_too_large",
                f"{total_uncompressed} > max {max_bytes}",
            )
        if (
            total_uncompressed >= _RATIO_CHECK_MIN_BYTES
            and (total_uncompressed / archive_len) > max_compression_ratio
        ):
            raise ArchiveValidationError(
                "compression_bomb",
                f"ratio {total_uncompressed / archive_len:.1f}x > max {max_compression_ratio}x",
            )
        validated.append(
            ValidatedMember(
                name=norm,
                size=int(member.size),
                is_dir=member.isdir(),
            )
        )
    return validated


def extract_validated_archive(
    path_or_bytes: Path | str | bytes,
    *,
    dest_dir: Path | str | None = None,
    max_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_members: int = DEFAULT_MAX_MEMBERS,
    max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES,
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO,
) -> Path:
    """Validate an archive and safely extract ONLY validated regular files into a temp/dest dir."""
    data = _read_archive_bytes(path_or_bytes, max_bytes)
    validate_package_archive(
        data,
        max_bytes=max_bytes,
        max_members=max_members,
        max_member_bytes=max_member_bytes,
        max_compression_ratio=max_compression_ratio,
    )

    if dest_dir is None:
        root = Path(tempfile.mkdtemp(prefix="tsarena_safe_extract_")).resolve()
    else:
        root = Path(dest_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)

    total_written = 0
    buf = io.BytesIO(data)
    if zipfile.is_zipfile(buf):
        buf.seek(0)
        with zipfile.ZipFile(buf, "r") as zf:
            for info in zf.infolist():
                norm = _validate_member_name(info.filename)
                if norm == ".":
                    continue
                target = (root / norm).resolve()
                if not target.is_relative_to(root):
                    raise ArchiveValidationError("path_escape", norm)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    written = 0
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        written += len(chunk)
                        total_written += len(chunk)
                        if written > max_member_bytes:
                            raise ArchiveValidationError("member_too_large", norm)
                        if total_written > max_bytes:
                            raise ArchiveValidationError("uncompressed_too_large", norm)
                        dst.write(chunk)
        return root

    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:*") as tf:
        for member in tf.getmembers():
            norm = _validate_member_name(member.name)
            if norm == ".":
                continue
            target = (root / norm).resolve()
            if not target.is_relative_to(root):
                raise ArchiveValidationError("path_escape", norm)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is None:
                continue
            with src_f, open(target, "wb") as dst:
                written = 0
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    total_written += len(chunk)
                    if written > max_member_bytes:
                        raise ArchiveValidationError("member_too_large", norm)
                    if total_written > max_bytes:
                        raise ArchiveValidationError("uncompressed_too_large", norm)
                    dst.write(chunk)
    return root


# --------------------------------------------------------------------------- Deterministic Image Builder
@dataclass(frozen=True)
class BuildManifest:
    """Content-addressed build manifest for a pinned ``VerifiersEnvSpec``."""

    spec_sha256: str
    worker_sha256: str
    base_image: str
    base_image_digest: str
    package_archive_sha256: str | None
    dockerfile_sha256: str
    manifest_sha256: str
    image_tag: str
    dockerfile: str
    spec: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_sha256": self.spec_sha256,
            "worker_sha256": self.worker_sha256,
            "base_image": self.base_image,
            "base_image_digest": self.base_image_digest,
            "package_archive_sha256": self.package_archive_sha256,
            "dockerfile_sha256": self.dockerfile_sha256,
            "manifest_sha256": self.manifest_sha256,
            "image_tag": self.image_tag,
            "spec": self.spec,
        }


def _safe_image_slug(package: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", package.lower().replace("/", "-")).strip("-")
    return slug or "env"


def render_dockerfile(
    spec: VerifiersEnvSpec,
    *,
    base_image: str = DEFAULT_BASE_IMAGE,
    package_filename: str | None = None,
    prebake_env_init: bool = True,
) -> str:
    """Render a deterministic, non-root, offline-ready Dockerfile for ``spec``."""
    verifiers_req = f"verifiers=={spec.verifiers_pin}"
    extra_pips = sorted(str(p) for p in spec.extra_pip if str(p).strip())
    hf_datasets = sorted(str(d) for d in spec.hf_datasets if str(d).strip())

    lines: list[str] = [
        f"FROM {base_image}",
        "",
        "ENV PIP_NO_CACHE_DIR=1 \\",
        "    PIP_DISABLE_PIP_VERSION_CHECK=1 \\",
        "    PYTHONUNBUFFERED=1 \\",
        "    PYTHONDONTWRITEBYTECODE=1 \\",
        "    HF_HOME=/opt/tsarena/hf_cache \\",
        "    NLTK_DATA=/opt/tsarena/nltk_data",
        "",
        "RUN groupadd -g 1000 tsarena && useradd -u 1000 -g 1000 -m -s /bin/sh tsarena \\",
        "    && mkdir -p /opt/tsarena/hf_cache /opt/tsarena/nltk_data /tmp/pkg \\",
        "    && chown -R 1000:1000 /opt/tsarena",
        "",
    ]

    pip_pkgs = [verifiers_req] + extra_pips
    pip_args = " ".join(json.dumps(p) for p in pip_pkgs)
    lines.append(f"RUN pip install --no-cache-dir {pip_args}")
    lines.append("")

    if package_filename:
        safe_fn = Path(package_filename).name
        lines.append(f"COPY package/{safe_fn} /tmp/pkg/{safe_fn}")
        lines.append(f"RUN pip install --no-cache-dir /tmp/pkg/{safe_fn} && rm -rf /tmp/pkg")
    else:
        pkg_ref = spec.package if spec.version in ("", "latest") else f"{spec.package}=={spec.version}"
        lines.append(f"RUN pip install --no-cache-dir {json.dumps(pkg_ref)}")
    lines.append("")

    lines.append("COPY verifiers_worker.py /opt/tsarena/verifiers_worker.py")
    lines.append("RUN chmod 0555 /opt/tsarena/verifiers_worker.py")
    lines.append("")

    # If nltk is installed, bake the 'words' corpus into NLTK_DATA, unzip if needed,
    # ensure world-readable permissions, and verify UID 1000 can load it at build time.
    if any("nltk" in p.lower() for p in extra_pips):
        nltk_bake = (
            "import os, zipfile, nltk; "
            "d = os.environ.get('NLTK_DATA', '/opt/tsarena/nltk_data'); "
            "os.makedirs(d, exist_ok=True); "
            "pkgs = ('words', 'averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger'); "
            "assert all(nltk.download(p, download_dir=d, quiet=False) for p in pkgs), 'nltk.download failed'; "
            "[zipfile.ZipFile(zp).extractall(os.path.dirname(zp)) for sub, p in (('corpora', 'words'), ('taggers', 'averaged_perceptron_tagger_eng'), ('taggers', 'averaged_perceptron_tagger')) for zp in (os.path.join(d, sub, p + '.zip'),) if os.path.exists(zp) and not os.path.isdir(os.path.join(d, sub, p))]"
        )
        nltk_verify = (
            "import os, nltk; "
            "os.setgid(1000); os.setuid(1000); "
            "p1 = nltk.data.find('corpora/words'); "
            "p2 = nltk.data.find('taggers/averaged_perceptron_tagger_eng'); "
            "print('NLTK verified as uid 1000:', p1, p2)"
        )
        lines.append(
            "RUN chown -R 0:0 /opt/tsarena/nltk_data && chmod 0755 /opt/tsarena/nltk_data && python3 -c "
            + json.dumps(nltk_bake)
            + " && chown -R 1000:1000 /opt/tsarena/nltk_data"
            + " && chmod -R a+rX /opt/tsarena/nltk_data"
            + " && python3 -c "
            + json.dumps(nltk_verify)
        )
        lines.append("")

    # Pre-bake HF datasets at build time so eval runs with --network=none
    if hf_datasets:
        ds_json = json.dumps(hf_datasets)
        lines.append(
            "RUN python3 -c "
            + json.dumps(
                f"import datasets; [datasets.load_dataset(d) for d in {ds_json}]"
            )
        )
        lines.append("")

    if prebake_env_init:
        init_payload = json.dumps(
            {
                "env_id": spec.resolved_env_id,
                "package": spec.package,
                "env_args": spec.normalized_dict()["env_args"],
                "loader_mode": spec.loader_mode,
                "eval_split": spec.eval_split,
            },
            sort_keys=True,
        )
        # Pre-bake env datasets/resources by invoking init once at build time
        prebake_script = (
            "import asyncio, json, sys; "
            "sys.path.insert(0, '/opt/tsarena'); "
            "import verifiers_worker as vw; "
            f"p = json.loads({init_payload!r}); "
            "w = vw.VerifiersWorker(vw._StdioRPCChannel()); "
            "asyncio.run(w.handle_init(p))"
        )
        lines.append(
            "RUN python3 -c "
            + json.dumps(prebake_script)
            + " && chown -R 1000:1000 /opt/tsarena/hf_cache /opt/tsarena/nltk_data"
            + " && chmod -R a+rX /opt/tsarena/hf_cache /opt/tsarena/nltk_data"
        )
        lines.append("")

    lines.extend(
        [
            "ENV HF_HUB_OFFLINE=1 \\",
            "    HF_DATASETS_OFFLINE=1 \\",
            "    TRANSFORMERS_OFFLINE=1",
            "",
            "USER 1000:1000",
            "WORKDIR /tmp",
            'ENTRYPOINT ["python3", "/opt/tsarena/verifiers_worker.py"]',
            "",
        ]
    )
    return "\n".join(lines)


def build_manifest(
    spec: VerifiersEnvSpec,
    *,
    base_image: str = DEFAULT_BASE_IMAGE,
    base_image_digest: str = DEFAULT_BASE_IMAGE_DIGEST,
    package_filename: str | None = None,
    package_archive_bytes: bytes | None = None,
    worker_script_path: Path | str = WORKER_SCRIPT_PATH,
    prebake_env_init: bool = True,
) -> BuildManifest:
    """Compute a deterministic, content-addressed ``BuildManifest`` for ``spec``."""
    norm_spec = spec.normalized_dict()
    spec_json = json.dumps(norm_spec, sort_keys=True, separators=(",", ":"))
    spec_sha256 = hashlib.sha256(spec_json.encode("utf-8")).hexdigest()

    worker_bytes = Path(worker_script_path).read_bytes()
    worker_sha256 = hashlib.sha256(worker_bytes).hexdigest()

    pkg_sha256 = (
        hashlib.sha256(package_archive_bytes).hexdigest()
        if package_archive_bytes is not None
        else None
    )

    dockerfile = render_dockerfile(
        spec,
        base_image=base_image,
        package_filename=package_filename,
        prebake_env_init=prebake_env_init,
    )
    dockerfile_sha256 = hashlib.sha256(dockerfile.encode("utf-8")).hexdigest()

    combined = json.dumps(
        {
            "spec_sha256": spec_sha256,
            "worker_sha256": worker_sha256,
            "base_image": base_image,
            "base_image_digest": base_image_digest,
            "package_archive_sha256": pkg_sha256,
            "dockerfile_sha256": dockerfile_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    manifest_sha256 = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    image_tag = f"tsarena-vf/{_safe_image_slug(spec.package)}:{manifest_sha256[:16]}"

    return BuildManifest(
        spec_sha256=spec_sha256,
        worker_sha256=worker_sha256,
        base_image=base_image,
        base_image_digest=base_image_digest,
        package_archive_sha256=pkg_sha256,
        dockerfile_sha256=dockerfile_sha256,
        manifest_sha256=manifest_sha256,
        image_tag=image_tag,
        dockerfile=dockerfile,
        spec=norm_spec,
    )


def prepare_build_context(
    manifest: BuildManifest,
    build_dir: Path | str,
    *,
    package_archive_bytes: bytes | None = None,
    package_filename: str | None = None,
    worker_script_path: Path | str = WORKER_SCRIPT_PATH,
) -> Path:
    """Write Dockerfile, worker script, manifest, and validated package archive into ``build_dir``.

    Untrusted package archives are NEVER extracted on the host.
    """
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)

    (root / "Dockerfile").write_text(manifest.dockerfile, encoding="utf-8")
    (root / "verifiers_worker.py").write_bytes(Path(worker_script_path).read_bytes())
    (root / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if package_archive_bytes is not None:
        if not package_filename:
            raise ValueError("package_filename is required when package_archive_bytes is provided")
        # Validate archive BEFORE staging it into the Docker build context
        validate_package_archive(package_archive_bytes)
        pkg_dir = root / "package"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / Path(package_filename).name).write_bytes(package_archive_bytes)

    return root


__all__ = [
    "ArchiveValidationError",
    "BuildManifest",
    "DEFAULT_BASE_IMAGE",
    "DEFAULT_BASE_IMAGE_DIGEST",
    "ValidatedMember",
    "build_manifest",
    "extract_validated_archive",
    "prepare_build_context",
    "render_dockerfile",
    "validate_package_archive",
]
