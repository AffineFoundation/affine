"""Tests for SN120 v2 launch docs: website/llms.txt and website/developers.html."""

from __future__ import annotations

import html
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

from tsarena.telemetry import layout, llms_txt
from tsarena.telemetry.privacy import ArtifactKind, PrivacyGuard

REPO_ROOT = Path(__file__).resolve().parents[2]
WEBSITE_DIR = REPO_ROOT / "website"
WEBSITE_LLMS_TXT = WEBSITE_DIR / "llms.txt"
DEVELOPERS_HTML = WEBSITE_DIR / "developers.html"

# Additional legacy / v1 terms that must not appear in SN120 v2 launch docs.
LAUNCH_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("affine-i-9b", re.compile(r"affine-i-9b", re.IGNORECASE)),
    ("inference api", re.compile(r"inference\s+api", re.IGNORECASE)),
    ("use the model", re.compile(r"use\s+the\s+model", re.IGNORECASE)),
    ("mimo", re.compile(r"\bmimo\b", re.IGNORECASE)),
    ("sprt", re.compile(r"\bsprt\b", re.IGNORECASE)),
    ("gate", re.compile(r"\bgate\b", re.IGNORECASE)),
    ("confirm", re.compile(r"\bconfirm(?:ed|ation|_ts)?\b", re.IGNORECASE)),
    ("z-bar", re.compile(r"z[-_ ]?bar", re.IGNORECASE)),
    ("benchmark-suite", re.compile(r"benchmark[-_ ]suite", re.IGNORECASE)),
    ("v1", re.compile(r"\bv1\b", re.IGNORECASE)),
    ("retired", re.compile(r"\bretired\b", re.IGNORECASE)),
    ("4,000 tasks", re.compile(r"4,?000\s+tasks", re.IGNORECASE)),
    ("10-winner payout", re.compile(r"10\s+most\s+recent|last\s+10\s+distinct", re.IGNORECASE)),
    ("commit 8b512a35", re.compile(r"8b512a35", re.IGNORECASE)),
    ("v2/miner/live_pool.py", re.compile(r"v2/miner/live_pool\.py", re.IGNORECASE)),
    ("miner/kit/generate.py", re.compile(r"miner/kit/generate\.py", re.IGNORECASE)),
    ("sn120-simple-guide", re.compile(r"sn120-simple-guide", re.IGNORECASE)),
    ("affine-inference", re.compile(r"affine-inference", re.IGNORECASE)),
)

# Explicit allowlist of non-telemetry https://affine.io paths permitted in launch docs:
# - "": root site URL
# - "llms.txt", "llms.txt?raw=1": plain-text contract URL
# - "mining.json": contract file consumed by v2/miner/affine_miner.py --mining-json
# - "ff/links": sealed upload links base URL consumed by v2/sn120_v2/links.py open --links-url
# - "public/telemetry/": documented prefix for the live chart telemetry feeds
# - "<path>": generic documentation template
AFFINE_IO_PATH_ALLOWLIST: frozenset[str] = frozenset(
    {
        "",
        "llms.txt",
        "llms.txt?raw=1",
        "mining.json",
        "ff/links",
        "public/telemetry/",
        "<path>",
    }
)

_REPO_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])((?:tsarena|v2|website|subnet|ops)/[A-Za-z0-9._/-]+)"
)
_AFFINE_URL_RE = re.compile(r"https://affine\.io(?:/([^\s`\"'<>),;]*))?")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"Authorization:\s*Bearer\s+[A-Za-z0-9._-]{12,}", re.IGNORECASE)),
)


class _HtmlLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.refs: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: v for k, v in attrs if v is not None}
        if "id" in attr_map:
            self.ids.add(attr_map["id"])
        for attr in ("href", "src"):
            if attr in attr_map:
                self.refs.append((tag, attr, attr_map[attr]))


class TestLaunchDocs(unittest.TestCase):
    def test_llms_txt_lists_all_telemetry_endpoints_and_no_legacy_terms(self) -> None:
        self.assertTrue(WEBSITE_LLMS_TXT.is_file(), f"missing {WEBSITE_LLMS_TXT}")
        text = WEBSITE_LLMS_TXT.read_text(encoding="utf-8")

        # Keep concise (< 200 lines).
        self.assertLessEqual(len(text.splitlines()), 200, "website/llms.txt should stay concise (<= 200 lines)")

        # Every TELEMETRY_ENDPOINTS entry must appear with exact key_template, format, cache_control, cadence.
        documented = llms_txt.extract_documented_endpoints(text)
        expected = {spec.name: spec.key_template for spec in layout.TELEMETRY_ENDPOINTS}
        self.assertEqual(documented, expected)

        for spec in layout.TELEMETRY_ENDPOINTS:
            row_prefix = f"| `{spec.name}` | `{spec.key_template}` | `{spec.format}` | `{spec.cache_control}` | {spec.cadence} |"
            self.assertIn(row_prefix, text, f"endpoint row mismatch for {spec.name}")

        # No banned legacy terms in website/llms.txt or website/developers.html.
        for doc_path in (WEBSITE_LLMS_TXT, DEVELOPERS_HTML):
            doc_text = doc_path.read_text(encoding="utf-8")
            self.assertEqual(
                llms_txt.find_banned_terms(doc_text),
                [],
                f"tsarena banned legacy terms found in {doc_path.name}",
            )
            for label, pat in LAUNCH_BANNED_PATTERNS:
                self.assertIsNone(
                    pat.search(doc_text),
                    f"banned launch term {label!r} found in {doc_path.name}",
                )

    def test_repo_paths_and_html_links_exist(self) -> None:
        for doc_path in (WEBSITE_LLMS_TXT, DEVELOPERS_HTML):
            doc_text = doc_path.read_text(encoding="utf-8")
            paths = sorted({m.group(1).rstrip(".,:;") for m in _REPO_PATH_RE.finditer(doc_text)})
            self.assertTrue(paths, f"expected at least one repo path in {doc_path.name}")
            for rel in paths:
                target = REPO_ROOT / rel
                self.assertTrue(
                    target.exists(),
                    f"dead repo path {rel!r} referenced in {doc_path.name}",
                )

        # Verify every local href/src and #anchor in website/developers.html resolves.
        parser = _HtmlLinkParser()
        parser.feed(DEVELOPERS_HTML.read_text(encoding="utf-8"))
        self.assertTrue(parser.refs)
        for tag, attr, val in parser.refs:
            if val.startswith("#"):
                self.assertIn(val[1:], parser.ids, f"missing anchor {val!r} in developers.html")
            elif val.startswith(("https://", "http://", "mailto:")):
                continue
            else:
                rel = val.lstrip("/").split("#", 1)[0].split("?", 1)[0]
                self.assertTrue(
                    (WEBSITE_DIR / rel).exists(),
                    f"dead local {tag}.{attr}={val!r} in developers.html",
                )

    def test_affine_io_urls_are_telemetry_keys_or_allowlisted(self) -> None:
        telemetry_keys = {spec.key_template for spec in layout.TELEMETRY_ENDPOINTS}
        for doc_path in (WEBSITE_LLMS_TXT, DEVELOPERS_HTML):
            doc_text = doc_path.read_text(encoding="utf-8")
            if doc_path.suffix == ".html":
                doc_text = html.unescape(doc_text)
            for m in _AFFINE_URL_RE.finditer(doc_text):
                raw_path = (m.group(1) or "").rstrip(".")
                if raw_path in telemetry_keys or raw_path in AFFINE_IO_PATH_ALLOWLIST:
                    continue
                self.fail(
                    f"unexpected https://affine.io/{raw_path} in {doc_path.name} "
                    "(must be a layout.py telemetry key or in AFFINE_IO_PATH_ALLOWLIST)"
                )

    def test_no_raw_ipv4_or_secret_like_strings(self) -> None:
        guard = PrivacyGuard()
        llms_text = WEBSITE_LLMS_TXT.read_text(encoding="utf-8")
        self.assertEqual(
            guard.validate_and_sanitize(
                layout.static_key("llms_txt"),
                llms_text,
                artifact_kind=ArtifactKind.LLMS_TXT,
            ),
            llms_text,
        )
        for doc_path in (WEBSITE_LLMS_TXT, DEVELOPERS_HTML):
            doc_text = doc_path.read_text(encoding="utf-8")
            self.assertIsNone(_IPV4_RE.search(doc_text), f"raw IPv4 found in {doc_path.name}")
            for label, pat in _SECRET_PATTERNS:
                self.assertIsNone(
                    pat.search(doc_text),
                    f"secret-like pattern {label!r} found in {doc_path.name}",
                )


if __name__ == "__main__":
    unittest.main()
