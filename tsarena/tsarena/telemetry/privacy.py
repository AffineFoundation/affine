"""Strict fail-closed privacy guard for SN120 v2 public R2 telemetry.

Every telemetry publish path MUST pass through ``PrivacyGuard`` before any
bytes are queued or written to an object store.

Hard-blocked (raises ``PrivacyViolationError``):
1. Batches (payloads, URLs, storage keys) of queued, failed, or unknown-status miners.
2. Trained LoRA weights/artifacts of failed, queued, or unknown-status miners.
3. Unknown miner status on any miner-scoped batch/LoRA artifact (fail-closed).
4. Credentials, API keys, tokens, mnemonics, private keys, IPv4/IPv6 addresses,
   host:port strings, SSH URLs/targets, internal hostnames, private/pending
   storage zones, and signed URL query strings in structured fields.

Free-text sanitization:
- Designated free-text fields (e.g. rollout ``stdout``, ``stderr``, ``output``,
  score ``trim_reason`` / ``dq_reason``) have secrets, tokens, private keys,
  mnemonics, URL credentials/queries, IPv4/IPv6, host:port, SSH URLs, and
  internal hostnames redacted to ``[REDACTED]`` rather than leaking.

Allowed:
- Crowned king batches and crowned king LoRAs immediately once crowned
  (``is_king=True`` or ``status == "crowned"``).
- Already-published king IDs remain allowed even if the miner is later demoted
  (demotion never retracts already-public king data).
"""

from __future__ import annotations

import copy
import ipaddress
import json
import os
import re
import threading
import unicodedata
from enum import Enum
from typing import Any, Mapping, Sequence

REDACTED = "[REDACTED]"

# Zero-width / invisible characters that could be used to evade substring/regex checks.
_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad\u034f\u180e]")


class MinerStatus(str, Enum):
    CROWNED = "crowned"
    QUEUED = "queued"
    TRAINING = "training"
    EVALUATING = "evaluating"
    SCORED = "scored"
    FAILED = "failed"
    DISQUALIFIED = "disqualified"
    DUPLICATE = "duplicate"
    DEMOTED = "demoted"
    UNKNOWN = "unknown"


class ArtifactKind(str, Enum):
    GENERIC_FEED = "generic_feed"
    ROLLOUT = "rollout"
    SCORES = "scores"
    MACHINES = "machines"
    QUEUE_AND_TRAINING = "queue_and_training"
    TASK_POOL = "task_pool"
    KING_MANIFEST = "king_manifest"
    KING_BATCH = "king_batch"
    KING_LORA = "king_lora"
    MINER_BATCH = "miner_batch"
    MINER_LORA = "miner_lora"
    LLMS_TXT = "llms_txt"


class PrivacyViolationError(ValueError):
    """Raised when a telemetry payload or key violates the public privacy policy.

    Error messages intentionally never echo raw secret values.
    """

    def __init__(self, violation_kind: str, reason: str, path: str = "$") -> None:
        self.violation_kind = violation_kind
        self.reason = reason
        self.path = path
        super().__init__(f"privacy violation [{violation_kind}] at {path}: {reason}")


# ---------------------------------------------------------------------------
# Field-name classification
# ---------------------------------------------------------------------------
# Free-text fields that are redacted/sanitized instead of hard-blocked for
# incidental secret/IP patterns (e.g. user code stdout/stderr in rollouts).
FREE_TEXT_FIELDS = frozenset({
    "stdout",
    "stderr",
    "output",
    "reason",
    "trim_reason",
    "dq_reason",
    "error_message",
    "log",
    "logs",
    "traceback",
})

# Field names that are ALWAYS forbidden in any public telemetry payload.
FORBIDDEN_CREDENTIAL_FIELDS = frozenset({
    "api_key",
    "apikey",
    "api_secret",
    "secret",
    "secret_key",
    "secret_access_key",
    "aws_secret_access_key",
    "access_key",
    "access_key_id",
    "aws_access_key_id",
    "private_key",
    "privkey",
    "signing_key",
    "mnemonic",
    "seed_phrase",
    "recovery_phrase",
    "passphrase",
    "password",
    "passwd",
    "token",
    "auth_token",
    "access_token",
    "refresh_token",
    "bearer_token",
    "authorization",
    "credential",
    "credentials",
    "ssh_key",
    "ssh_private_key",
    "ssh_host",
    "ssh_user",
    "ssh_port",
    "ssh_url",
    "ssh_target",
    "presigned_url",
    "put_url",
    "put_headers",
    "signed_url",
    "r2_endpoint",
    "endpoint_url",
    "account_id",
    "r2_account_id",
    "ip",
    "ip_address",
    "ipv4",
    "ipv6",
    "host",
    "hostname",
    "internal_host",
    "internal_hostname",
    "host_port",
    "port",
    "ssh_port",
    "private_ip",
    "public_ip",
})

# Field names that indicate miner batch or LoRA content/location leaks when
# present outside an authorized crowned king artifact.
FORBIDDEN_NON_KING_ARTIFACT_FIELDS = frozenset({
    "batch_payload",
    "batch_content",
    "batch_contents",
    "batch_bytes",
    "batch_data",
    "batch_url",
    "batch_download_url",
    "batch_presigned_url",
    "batch_key",
    "batch_storage_key",
    "batch_path",
    "queued_batches",
    "failed_batches",
    "miner_batches",
    "lora_url",
    "lora_download_url",
    "lora_weights",
    "lora_bytes",
    "lora_data",
    "lora_key",
    "lora_storage_key",
    "lora_path",
    "adapter_bytes",
    "adapter_url",
    "adapter_weights",
    "adapter_key",
    "groups",
    "sft",
    "stages",
})

# Subset allowed specifically inside an authorized crowned king_manifest.
_KING_MANIFEST_ALLOWED_FIELDS = frozenset({"batch_key", "lora_files"})
# Subset allowed specifically inside an authorized crowned king_batch.
_KING_BATCH_ALLOWED_FIELDS = frozenset({"groups", "sft", "stages", "batch_data"})

# ---------------------------------------------------------------------------
# Secret, credential, and network-identity detection patterns
# ---------------------------------------------------------------------------
ENV_SECRET_NAME_RE = re.compile(
    r"KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|ENDPOINT|ACCOUNT|MNEMONIC|PRIVATE",
    re.IGNORECASE,
)
ENV_SECRET_MIN_LEN = 8

_PRIVATE_ZONE_RE = re.compile(
    r"(?i)(?:^|[\s'\"(=:/])(?:private/|pending/|s3://|r2://|gs://)"
)
_SSH_URL_RE = re.compile(
    r"(?i)\b(?:ssh|sftp|scp)://[^\s'\"<>]+"
)
_SSH_USER_HOST_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9._%+-])\b(?:root|ubuntu|admin|ec2-user|debian|centos|bb|const)@[A-Za-z0-9][A-Za-z0-9._-]{1,}(?::\d{1,5})?\b"
)
_URL_LOGIN_RE = re.compile(r"(?i)\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/@?#]+@[^\s'\"<>]*")
_URL_QUERY_RE = re.compile(r"(?i)(\b[A-Za-z][A-Za-z0-9+.-]*://[^\s?'\"<>]*)\?[^\s'\"<>]+")
_BARE_SECRET_QUERY_RE = re.compile(
    r"(?i)\?(?:[^&\s'\"<>]*&)*(?:x-amz-signature|x-amz-credential|signature|sig|token|api[_-]?key|secret|auth|access_token|password)=[^\s'\"<>]+"
)
_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
    re.IGNORECASE,
)
_KNOWN_TOKEN_RE = re.compile(
    r"(?:"
    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bASIA[0-9A-Z]{16}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}\b"
    r"|\bhf_[A-Za-z0-9]{20,}\b"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
    r")"
)
_NAMED_SECRET_RE = re.compile(
    r"(?i)\b((?:[\w-]*[_-])?(?:api[_-]?key|access[_-]?key(?:_id)?|secret(?:_access)?[_-]?key|secret|signature|credential|password|passwd|passphrase|private[_-]?key|mnemonic|seed[_-]?phrase|token|authorization|bearer)"
    r"[\"']?\s*[:=]\s*[\"']?(?:(?:bearer|basic)\s+)?)(?!\[REDACTED\])[^\s,;&'\"<>)}\]]+"
)
_BEARER_HEADER_RE = re.compile(
    r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{12,}"
)
# IPV4 (validated via ipaddress.IPv4Address to avoid version strings)
_IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?!\w|\.\d)")
# Bracketed IPv6 or bare IPv6 (validated via ipaddress.IPv6Address to avoid ISO timestamps)
_BRACKET_IPV6_RE = re.compile(r"\[([0-9A-Fa-f:]+)\](?::\d{1,5})?")
_IPV6_RE = re.compile(r"(?<![\w:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])")
# host:port (excluding http(s):// scheme colons and ISO timestamps HH:MM:SS)
_HOST_PORT_RE = re.compile(
    r"(?<![A-Za-z0-9._:/-])"
    r"([A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*)"
    r":(\d{2,5})"
    r"(?![A-Za-z0-9._:-])"
)
# CLI port flags (-p <port>, -P <port>, --port <port>, --port=<port>, docker -p <host>:<container>)
_CLI_PORT_FLAG_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(--port(?:\s+|=)|-[pP]\s+)(\d{1,5}(?::\d{1,5})?)(?![\d.])"
)
# Named port assignments (port=8080, ssh_port=2222, daemon-port: 8780) — avoids "support=10" / "report=20"
_NAMED_PORT_RE = re.compile(
    r"(?i)\b((?:[A-Za-z0-9_-]*[_-])?port[\"']?\s*[:=]\s*[\"']?)(\d{1,5})(?![\d.])"
)
# Bare port left dangling right after a redacted host token (e.g. "[REDACTED]:8780")
_REDACTED_HOST_PORT_RE = re.compile(r"\[REDACTED\]:(\d{1,5})(?![\d.])")
# Internal hostnames
_INTERNAL_HOST_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9._-])"
    r"(?:"
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:internal|local|lan|corp|intranet|home\.arpa|cluster\.local|compute\.internal|svc\.cluster\.local|pod\.cluster\.local|r2\.cloudflarestorage\.com)"
    r"|\blocalhost\b"
    r"|\bip-\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}\b"
    r")(?![A-Za-z0-9._-])"
)

# Common BIP39 seed-phrase words (representative high-signal subset + 12/24 word detector)
_BIP39_SAMPLE_WORDS = frozenset({
    "abandon", "ability", "able", "about", "above", "absent", "absorb", "abstract",
    "absurd", "abuse", "access", "accident", "account", "accuse", "achieve", "acid",
    "acoustic", "acquire", "across", "act", "action", "actor", "actress", "actual",
    "adapt", "add", "addict", "address", "adjust", "admit", "adult", "advance",
    "advice", "aerobic", "affair", "afford", "afraid", "again", "age", "agent",
    "agree", "ahead", "aim", "air", "airport", "aisle", "alarm", "album",
    "alcohol", "alert", "alien", "all", "alley", "allow", "almost", "alone",
    "alpha", "already", "also", "alter", "always", "amateur", "amazing", "among",
    "amount", "amused", "analyst", "anchor", "ancient", "anger", "angle", "angry",
    "animal", "ankle", "announce", "annual", "another", "answer", "antenna", "antique",
    "anxiety", "any", "apart", "apology", "appear", "apple", "approve", "april",
    "arch", "arctic", "area", "arena", "argue", "arm", "armed", "armor",
    "army", "around", "arrange", "arrest", "arrive", "arrow", "art", "artefact",
    "artist", "artwork", "ask", "aspect", "assault", "asset", "assist", "assume",
    "asthma", "athlete", "atom", "attack", "attend", "attitude", "attract", "auction",
    "audit", "august", "aunt", "author", "auto", "autumn", "average", "avocado",
    "avoid", "awake", "aware", "away", "awesome", "awful", "awkward", "axis",
    "baby", "bachelor", "bacon", "badge", "bag", "balance", "balcony", "ball",
    "bamboo", "banana", "banner", "bar", "barely", "bargain", "barrel", "base",
    "basic", "basket", "battle", "beach", "bean", "beauty", "because", "become",
    "beef", "before", "begin", "behave", "behind", "believe", "below", "belt",
    "bench", "benefit", "best", "betray", "better", "between", "beyond", "bicycle",
    "bid", "bike", "bind", "biology", "bird", "birth", "bitter", "black",
    "blade", "blame", "blanket", "blast", "bleak", "bless", "blind", "blood",
    "blossom", "blouse", "blue", "blur", "blush", "board", "boat", "body",
    "boil", "bomb", "bone", "bonus", "book", "boost", "border", "boring",
    "borrow", "boss", "bottom", "bounce", "box", "boy", "bracket", "brain",
    "brand", "brass", "brave", "bread", "breeze", "brick", "bridge", "brief",
    "bright", "bring", "brisk", "broccoli", "broken", "bronze", "broom", "brother",
    "brown", "brush", "bubble", "buddy", "budget", "buffalo", "build", "bulb",
    "bulk", "bullet", "bundle", "bunker", "burden", "burger", "burst", "bus",
    "business", "busy", "butter", "buyer", "buzz", "cabbage", "cabin", "cable",
    "cactus", "cage", "cake", "call", "calm", "camera", "camp", "can",
    "canal", "cancel", "candy", "cannon", "canoe", "canvas", "canyon", "capable",
    "capital", "captain", "car", "carbon", "card", "cargo", "carpet", "carry",
    "cart", "case", "cash", "casino", "castle", "casual", "cat", "catalog",
    "catch", "category", "cattle", "caught", "cause", "caution", "cave", "ceiling",
    "celery", "cement", "census", "century", "cereal", "certain", "chair", "chalk",
    "champion", "change", "chaos", "chapter", "charge", "chase", "chat", "cheap",
    "check", "cheese", "chef", "cherry", "chest", "chicken", "chief", "child",
    "chimney", "choice", "choose", "chronic", "chuckle", "chunk", "churn", "cigar",
    "cinnamon", "circle", "citizen", "city", "civil", "claim", "clap", "clarify",
    "claw", "clay", "clean", "clerk", "clever", "click", "client", "cliff",
    "climb", "clinic", "clip", "clock", "clog", "close", "cloth", "cloud",
    "clown", "club", "clump", "cluster", "clutch", "coach", "coast", "coconut",
    "code", "coffee", "coil", "coin", "collect", "color", "column", "combine",
    "come", "comfort", "comic", "common", "company", "concert", "conduct", "confirm",
    "congress", "connect", "consider", "control", "convince", "cook", "cool", "copper",
    "copy", "coral", "core", "corn", "correct", "cost", "cotton", "couch",
    "country", "couple", "course", "cousin", "cover", "coyote", "crack", "cradle",
    "craft", "cram", "crane", "crash", "crater", "crawl", "crazy", "cream",
    "credit", "creek", "crew", "cricket", "crime", "crisp", "critic", "crop",
    "cross", "crouch", "crowd", "crucial", "cruel", "cruise", "crumble", "crunch",
    "crush", "cry", "crystal", "cube", "culture", "cup", "cupboard", "curious",
    "current", "curtain", "curve", "cushion", "custom", "cute", "cycle", "zoo",
    "zebra", "zero", "zone", "wallet", "whisper", "window", "winner", "winter",
    "wisdom", "witch", "witness", "wolf", "woman", "wonder", "wood", "wool",
    "word", "work", "world", "worry", "worth", "wrap", "wreck", "wrestle",
    "wrist", "write", "wrong", "yard", "year", "yellow", "you", "young", "youth",
})
_MNEMONIC_WINDOW_RE = re.compile(r"\b(?:[a-z]{3,8}\s+){11,23}[a-z]{3,8}\b")

# Scheme prefixes that are NOT host:port
_NON_HOST_PREFIXES = frozenset({"http", "https", "ftp", "mailto", "data", "urn", "sha256", "epoch", "seat", "king", "v2"})


def normalize_text(text: str) -> str:
    """NFKC-normalize and strip invisible zero-width characters to prevent evasion."""
    return _INVISIBLE_RE.sub("", unicodedata.normalize("NFKC", text))


def normalize_field_name(name: str) -> str:
    """Normalize a dict key for case/unicode-insensitive forbidden-field matching."""
    cleaned = normalize_text(str(name)).strip().lower()
    return re.sub(r"[\s-]+", "_", cleaned)


def _is_valid_ipv4(candidate: str) -> bool:
    host = candidate.split(":", 1)[0]
    try:
        ipaddress.IPv4Address(host)
        return True
    except ValueError:
        return False


def _is_valid_ipv6(candidate: str) -> bool:
    # Reject ISO-8601 time segments like 12:34:56
    if re.fullmatch(r"\d{2}:\d{2}:\d{2}", candidate):
        return False
    try:
        ipaddress.IPv6Address(candidate)
        return True
    except ValueError:
        return False


def _is_valid_port_spec(spec: str) -> bool:
    parts = spec.split(":")
    if not parts or len(parts) > 2:
        return False
    for p in parts:
        try:
            num = int(p)
        except ValueError:
            return False
        if not (1 <= num <= 65535):
            return False
    return True


def _is_host_port(match: re.Match[str]) -> bool:
    host, port_s = match.group(1), match.group(2)
    if host.lower() in _NON_HOST_PREFIXES:
        return False
    try:
        port = int(port_s)
    except ValueError:
        return False
    if not (1 <= port <= 65535):
        return False
    # Avoid matching plain ratio/score labels like "T1:10" or "v2:100" when single short token
    # without dot/hyphen/known host prefix; require dot, hyphen, localhost, or common service port.
    host_l = host.lower()
    if "." in host_l or "-" in host_l or host_l == "localhost":
        return True
    if port in (22, 80, 443, 3000, 5432, 6379, 8000, 8080, 8443, 8888, 9000, 9090):
        return True
    return False


def _looks_like_mnemonic(text: str) -> bool:
    """Detect 12-to-24 word lowercase BIP39-like mnemonic phrases."""
    norm = normalize_text(text)
    for match in _MNEMONIC_WINDOW_RE.finditer(norm):
        words = match.group(0).split()
        if len(words) in (12, 15, 18, 21, 24):
            hits = sum(1 for w in words if w in _BIP39_SAMPLE_WORDS)
            if hits >= max(6, len(words) // 2):
                return True
    return False


def _collect_env_secrets(environ: Mapping[str, str] | None) -> tuple[str, ...]:
    env = os.environ if environ is None else environ
    vals = {
        v.strip()
        for k, v in env.items()
        if ENV_SECRET_NAME_RE.search(k) and isinstance(v, str) and len(v.strip()) >= ENV_SECRET_MIN_LEN
    }
    return tuple(sorted(vals, key=len, reverse=True))


def detect_sensitive_text(
    text: str,
    *,
    env_secrets: Sequence[str] = (),
    allow_public_urls: bool = True,
) -> str | None:
    """Return a short violation kind if ``text`` contains forbidden sensitive data, else None."""
    norm = normalize_text(text)

    for secret in env_secrets:
        if secret and (secret in text or secret in norm):
            return "env_secret"

    if _PEM_KEY_RE.search(norm):
        return "private_key"

    if _KNOWN_TOKEN_RE.search(norm):
        return "api_token"

    if _BEARER_HEADER_RE.search(norm):
        return "auth_header"

    if _NAMED_SECRET_RE.search(norm):
        return "named_secret"

    if _SSH_URL_RE.search(norm) or _SSH_USER_HOST_RE.search(norm):
        return "ssh_reference"

    if _URL_LOGIN_RE.search(norm):
        return "url_credentials"

    if _URL_QUERY_RE.search(norm) or _BARE_SECRET_QUERY_RE.search(norm):
        return "url_query_string"

    if _PRIVATE_ZONE_RE.search(norm):
        return "private_storage_zone"

    if _INTERNAL_HOST_RE.search(norm):
        return "internal_hostname"

    for m in _IPV4_RE.finditer(norm):
        if _is_valid_ipv4(m.group(0)):
            return "ipv4_address"

    for m in _BRACKET_IPV6_RE.finditer(norm):
        if _is_valid_ipv6(m.group(1)):
            return "ipv6_address"

    for m in _IPV6_RE.finditer(norm):
        if _is_valid_ipv6(m.group(0)):
            return "ipv6_address"

    for m in _HOST_PORT_RE.finditer(norm):
        if _is_host_port(m):
            return "host_port"

    for m in _CLI_PORT_FLAG_RE.finditer(norm):
        if _is_valid_port_spec(m.group(2)):
            return "port_reference"

    for m in _NAMED_PORT_RE.finditer(norm):
        if _is_valid_port_spec(m.group(2)):
            return "port_reference"

    if _looks_like_mnemonic(norm):
        return "mnemonic_phrase"

    return None


def sanitize_free_text(
    text: str,
    *,
    env_secrets: Sequence[str] = (),
) -> str:
    """Redact credentials, tokens, keys, mnemonics, IPs, host:port, SSH, and internal hosts in free text."""
    if not text:
        return text

    # Normalize invisible characters first so obfuscated secrets are caught cleanly.
    out = normalize_text(text)

    for secret in env_secrets:
        if secret:
            out = out.replace(secret, REDACTED)

    out = _PEM_KEY_RE.sub(REDACTED, out)
    out = _KNOWN_TOKEN_RE.sub(REDACTED, out)
    out = _BEARER_HEADER_RE.sub(REDACTED, out)
    out = _SSH_URL_RE.sub(REDACTED, out)
    out = _SSH_USER_HOST_RE.sub(REDACTED, out)
    out = _URL_LOGIN_RE.sub(REDACTED, out)
    out = _URL_QUERY_RE.sub(lambda m: f"{m.group(1)}?{REDACTED}", out)
    out = _BARE_SECRET_QUERY_RE.sub(f"?{REDACTED}", out)
    out = _NAMED_SECRET_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", out)
    out = _PRIVATE_ZONE_RE.sub(lambda m: m.group(0)[0] + REDACTED if m.group(0)[0].isspace() else REDACTED, out)
    out = _INTERNAL_HOST_RE.sub(REDACTED, out)
    out = _IPV4_RE.sub(lambda m: REDACTED if _is_valid_ipv4(m.group(0)) else m.group(0), out)
    out = _BRACKET_IPV6_RE.sub(lambda m: REDACTED if _is_valid_ipv6(m.group(1)) else m.group(0), out)
    out = _IPV6_RE.sub(lambda m: REDACTED if _is_valid_ipv6(m.group(0)) else m.group(0), out)
    out = _HOST_PORT_RE.sub(lambda m: REDACTED if _is_host_port(m) else m.group(0), out)
    out = _CLI_PORT_FLAG_RE.sub(
        lambda m: f"{m.group(1)}{REDACTED}" if _is_valid_port_spec(m.group(2)) else m.group(0),
        out,
    )
    out = _NAMED_PORT_RE.sub(
        lambda m: f"{m.group(1)}{REDACTED}" if _is_valid_port_spec(m.group(2)) else m.group(0),
        out,
    )
    out = _REDACTED_HOST_PORT_RE.sub(
        lambda m: REDACTED if _is_valid_port_spec(m.group(1)) else m.group(0),
        out,
    )

    def _redact_mnemonic(match: re.Match[str]) -> str:
        words = match.group(0).split()
        if len(words) in (12, 15, 18, 21, 24):
            hits = sum(1 for w in words if w in _BIP39_SAMPLE_WORDS)
            if hits >= max(6, len(words) // 2):
                return REDACTED
        return match.group(0)

    out = _MNEMONIC_WINDOW_RE.sub(_redact_mnemonic, out)
    return out


# ---------------------------------------------------------------------------
# Fail-closed PrivacyGuard
# ---------------------------------------------------------------------------
class PrivacyGuard:
    """Fail-closed privacy gate for all public R2 telemetry publications."""

    def __init__(
        self,
        *,
        environ: Mapping[str, str] | None = None,
        extra_secrets: Sequence[str] = (),
        max_depth: int = 32,
    ) -> None:
        self._lock = threading.RLock()
        self._max_depth = max_depth
        env_secs = _collect_env_secrets(environ)
        extras = tuple(s.strip() for s in extra_secrets if isinstance(s, str) and len(s.strip()) >= ENV_SECRET_MIN_LEN)
        self._env_secrets = tuple(sorted(set(env_secs) | set(extras), key=len, reverse=True))
        # Tracks king_ids that have already been crowned and published, so
        # subsequent king demotion never retracts already-public king data.
        self._public_king_ids: set[str] = set()

    def register_crowned_king(self, king_id: str) -> None:
        """Record a crowned king_id as permanently public."""
        if not king_id or not isinstance(king_id, str):
            raise PrivacyViolationError("invalid_king_id", "king_id must be a non-empty string")
        with self._lock:
            self._public_king_ids.add(king_id)

    def is_already_public_king(self, king_id: str | None) -> bool:
        if not king_id:
            return False
        with self._lock:
            return king_id in self._public_king_ids

    def is_king_artifact_allowed(
        self,
        *,
        miner_status: str | MinerStatus | None = None,
        is_king: bool = False,
        king_id: str | None = None,
    ) -> bool:
        """Return True ONLY if miner is explicitly crowned or already a public king (fail-closed)."""
        with self._lock:
            if king_id and king_id in self._public_king_ids:
                return True
            if is_king is True:
                if king_id:
                    self._public_king_ids.add(king_id)
                return True
            if isinstance(miner_status, MinerStatus):
                norm = miner_status.value
            elif isinstance(miner_status, str):
                norm = normalize_text(miner_status).strip().lower()
            else:
                norm = ""
            if norm == MinerStatus.CROWNED.value:
                if king_id:
                    self._public_king_ids.add(king_id)
                return True
            return False

    def guard_key(self, key: str) -> str:
        """Validate that an R2 destination key is strictly within ``public/`` and safe."""
        if not isinstance(key, str) or not key:
            raise PrivacyViolationError("invalid_key", "destination key must be a non-empty string", path="key")
        norm = normalize_text(key)
        if norm != key:
            raise PrivacyViolationError("unicode_key", "destination key contains non-canonical or invisible characters", path="key")
        low = norm.lower()
        if not norm.startswith("public/"):
            raise PrivacyViolationError("non_public_zone", "destination key must start with 'public/'", path="key")
        if ".." in norm or "\\" in norm or "?" in norm or "#" in norm or any(ord(c) < 32 for c in norm):
            raise PrivacyViolationError("unsafe_key", "destination key contains forbidden path/query characters", path="key")
        if "private/" in low or "pending/" in low:
            raise PrivacyViolationError("private_zone_key", "destination key references private/ or pending/ zone", path="key")
        return key

    def guard_artifact_authorization(
        self,
        *,
        artifact_kind: ArtifactKind | str,
        miner_status: str | MinerStatus | None = None,
        is_king: bool = False,
        king_id: str | None = None,
    ) -> None:
        """Fail-closed authorization for miner batches and LoRAs."""
        kind = ArtifactKind(artifact_kind) if not isinstance(artifact_kind, ArtifactKind) else artifact_kind
        if kind in (ArtifactKind.MINER_BATCH, ArtifactKind.MINER_LORA, ArtifactKind.KING_BATCH, ArtifactKind.KING_LORA, ArtifactKind.KING_MANIFEST):
            if not self.is_king_artifact_allowed(miner_status=miner_status, is_king=is_king, king_id=king_id):
                status_label = miner_status.value if isinstance(miner_status, MinerStatus) else (miner_status or "unknown")
                raise PrivacyViolationError(
                    "unauthorized_miner_artifact",
                    f"blocked {kind.value} for non-crowned miner (status={status_label!r}, is_king={bool(is_king)})",
                    path="authorization",
                )

    def validate_and_sanitize(
        self,
        key: str,
        payload: Any,
        *,
        artifact_kind: ArtifactKind | str = ArtifactKind.GENERIC_FEED,
        miner_status: str | MinerStatus | None = None,
        is_king: bool = False,
        king_id: str | None = None,
    ) -> Any:
        """Validate key, authorization, and payload recursively; sanitize designated free text.

        Returns a sanitized deep copy of ``payload`` (for dicts/lists/strings) or
        validates raw ``bytes`` for binary king LoRA artifacts.
        """
        self.guard_key(key)
        kind = ArtifactKind(artifact_kind) if not isinstance(artifact_kind, ArtifactKind) else artifact_kind
        self.guard_artifact_authorization(
            artifact_kind=kind,
            miner_status=miner_status,
            is_king=is_king,
            king_id=king_id,
        )

        # Binary king LoRA artifacts: authorization already enforced above;
        # verify destination key is strictly under public/telemetry/kings/{king_id}/lora/
        if isinstance(payload, (bytes, bytearray)):
            if kind != ArtifactKind.KING_LORA:
                raise PrivacyViolationError(
                    "unexpected_binary_payload",
                    f"raw binary payload is only permitted for {ArtifactKind.KING_LORA.value}",
                    path="$",
                )
            if not key.startswith("public/telemetry/kings/") or "/lora/" not in key:
                raise PrivacyViolationError(
                    "invalid_lora_key",
                    "king LoRA binary must be published under public/telemetry/kings/{king_id}/lora/",
                    path="key",
                )
            return bytes(payload)

        if isinstance(payload, str):
            if kind == ArtifactKind.LLMS_TXT:
                violation = detect_sensitive_text(payload, env_secrets=self._env_secrets)
                if violation is not None:
                    raise PrivacyViolationError(violation, f"forbidden sensitive pattern ({violation}) in llms.txt", path="$")
                return payload
            # Treat standalone string payload as structured text (hard-block)
            violation = detect_sensitive_text(payload, env_secrets=self._env_secrets)
            if violation is not None:
                raise PrivacyViolationError(violation, f"forbidden sensitive pattern ({violation})", path="$")
            return payload

        return self._walk(copy.deepcopy(payload), path="$", kind=kind, in_free_text=False, depth=0)

    def validate_and_sanitize_jsonl(
        self,
        key: str,
        records: Sequence[Mapping[str, Any]],
        *,
        artifact_kind: ArtifactKind | str = ArtifactKind.ROLLOUT,
        miner_status: str | MinerStatus | None = None,
        is_king: bool = False,
        king_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Validate and sanitize every line of a JSONL stream."""
        self.guard_key(key)
        kind = ArtifactKind(artifact_kind) if not isinstance(artifact_kind, ArtifactKind) else artifact_kind
        self.guard_artifact_authorization(
            artifact_kind=kind,
            miner_status=miner_status,
            is_king=is_king,
            king_id=king_id,
        )
        sanitized: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                raise PrivacyViolationError("invalid_jsonl_record", "JSONL record must be a mapping", path=f"$[{idx}]")
            clean = self._walk(copy.deepcopy(dict(rec)), path=f"$[{idx}]", kind=kind, in_free_text=False, depth=0)
            sanitized.append(clean)
        return sanitized

    def validate_raw_jsonl_bytes(
        self,
        key: str,
        raw: bytes,
        *,
        artifact_kind: ArtifactKind | str = ArtifactKind.ROLLOUT,
    ) -> bytes:
        """Parse, validate, sanitize, and re-serialize raw JSONL bytes."""
        text = raw.decode("utf-8")
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        clean = self.validate_and_sanitize_jsonl(key, records, artifact_kind=artifact_kind)
        return ("\n".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) for r in clean) + ("\n" if clean else "")).encode("utf-8")

    # -----------------------------------------------------------------------
    # Recursive structural inspector
    # -----------------------------------------------------------------------
    def _walk(
        self,
        value: Any,
        *,
        path: str,
        kind: ArtifactKind,
        in_free_text: bool,
        depth: int,
    ) -> Any:
        if depth > self._max_depth:
            raise PrivacyViolationError("max_depth_exceeded", "payload nesting exceeds safe inspection depth", path=path)

        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for raw_k, v in value.items():
                k_str = str(raw_k)
                norm_k = normalize_field_name(k_str)
                child_path = f"{path}.{k_str}"

                # 1. Always-forbidden credential / network-identity field names
                if norm_k in FORBIDDEN_CREDENTIAL_FIELDS:
                    raise PrivacyViolationError(
                        "forbidden_field",
                        f"field {norm_k!r} is forbidden in public telemetry",
                        path=child_path,
                    )

                # 2. Non-king batch / LoRA artifact field names
                if norm_k in FORBIDDEN_NON_KING_ARTIFACT_FIELDS:
                    allowed = (
                        (kind == ArtifactKind.KING_MANIFEST and norm_k in _KING_MANIFEST_ALLOWED_FIELDS)
                        or (kind == ArtifactKind.KING_BATCH and norm_k in _KING_BATCH_ALLOWED_FIELDS)
                    )
                    if not allowed:
                        raise PrivacyViolationError(
                            "forbidden_artifact_field",
                            f"non-king artifact field {norm_k!r} is forbidden in {kind.value}",
                            path=child_path,
                        )

                # 3. Check the key name itself for embedded secrets/zones/IPs
                key_violation = detect_sensitive_text(k_str, env_secrets=self._env_secrets)
                if key_violation is not None:
                    raise PrivacyViolationError(
                        key_violation,
                        f"sensitive pattern ({key_violation}) in object key",
                        path=child_path,
                    )

                # 4. Determine whether this field is designated free text (only in rollout/scores/task_pool/king_batch)
                child_free_text = (
                    in_free_text
                    or (
                        norm_k in FREE_TEXT_FIELDS
                        and kind in (ArtifactKind.ROLLOUT, ArtifactKind.SCORES, ArtifactKind.KING_BATCH)
                    )
                )

                # 5. Extra check for king_manifest batch_key: must stay under public/telemetry/kings/
                if kind == ArtifactKind.KING_MANIFEST and norm_k == "batch_key" and isinstance(v, str):
                    self.guard_key(v)
                    if not v.startswith("public/telemetry/kings/"):
                        raise PrivacyViolationError(
                            "invalid_king_batch_key",
                            "king manifest batch_key must be under public/telemetry/kings/",
                            path=child_path,
                        )

                out[k_str] = self._walk(v, path=child_path, kind=kind, in_free_text=child_free_text, depth=depth + 1)
            return out

        if isinstance(value, (list, tuple)):
            return [
                self._walk(item, path=f"{path}[{i}]", kind=kind, in_free_text=in_free_text, depth=depth + 1)
                for i, item in enumerate(value)
            ]

        if isinstance(value, str):
            if in_free_text:
                return sanitize_free_text(value, env_secrets=self._env_secrets)
            violation = detect_sensitive_text(value, env_secrets=self._env_secrets)
            if violation is not None:
                raise PrivacyViolationError(
                    violation,
                    f"forbidden sensitive pattern ({violation}) in public field",
                    path=path,
                )
            return value

        return value
