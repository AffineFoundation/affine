"""Unit tests for tsarena.telemetry.llms_txt and committed tsarena/docs/llms.txt."""

from __future__ import annotations

import unittest
from pathlib import Path

from tsarena.telemetry import layout, llms_txt
from tsarena.telemetry.privacy import ArtifactKind, PrivacyGuard
from tsarena.telemetry.publisher import InMemoryObjectStore, R2TelemetryEmitter, TelemetryPublisher

DOCS_LLMS_TXT = Path(__file__).resolve().parents[1] / "docs" / "llms.txt"


class TestLlmsTxtGenerator(unittest.TestCase):
    def test_endpoints_match_layout_both_directions(self) -> None:
        rendered = llms_txt.generate_llms_txt()
        documented = llms_txt.extract_documented_endpoints(rendered)
        expected = {spec.name: spec.key_template for spec in layout.TELEMETRY_ENDPOINTS}

        # Direction 1: every layout endpoint is documented with exact key_template
        for name, key_template in expected.items():
            self.assertIn(name, documented, f"missing endpoint in llms.txt: {name}")
            self.assertEqual(documented[name], key_template, f"key mismatch for {name}")

        # Direction 2: no undocumented/extra endpoints exist in llms.txt
        self.assertEqual(set(documented.keys()), set(expected.keys()))
        self.assertEqual(documented, expected)

    def test_zero_stale_legacy_terms(self) -> None:
        rendered = llms_txt.generate_llms_txt()
        hits = llms_txt.find_banned_terms(rendered)
        self.assertEqual(hits, [], f"stale legacy terms found in llms.txt: {hits}")

        # Sanity-check the detector itself catches legacy terms
        self.assertIn("9b", llms_txt.find_banned_terms("Uses Qwen 9B model"))
        self.assertIn("sprt", llms_txt.find_banned_terms("Uses SPRT stopping"))
        self.assertIn("gate-pool", llms_txt.find_banned_terms("Reads gate-pool tasks"))
        self.assertIn("crown bar", llms_txt.find_banned_terms("Requires passing the crown bar"))

    def test_committed_docs_llms_txt_equals_freshly_generated(self) -> None:
        self.assertTrue(DOCS_LLMS_TXT.is_file(), f"missing {DOCS_LLMS_TXT}")
        committed = DOCS_LLMS_TXT.read_text(encoding="utf-8")
        fresh = llms_txt.generate_llms_txt()
        self.assertEqual(committed, fresh, "tsarena/docs/llms.txt is out of sync with generate_llms_txt()")

    def test_llms_txt_passes_privacy_guard_and_publishes(self) -> None:
        rendered = llms_txt.generate_llms_txt()
        guard = PrivacyGuard()
        clean = guard.validate_and_sanitize(
            layout.static_key("llms_txt"),
            rendered,
            artifact_kind=ArtifactKind.LLMS_TXT,
        )
        self.assertEqual(clean, rendered)

        store = InMemoryObjectStore()
        pub = TelemetryPublisher(store, privacy_guard=guard, flush_interval_s=0.05)
        emitter = R2TelemetryEmitter(pub)
        try:
            emitter.publish_llms_txt(rendered)
            self.assertTrue(pub.flush(timeout_s=2.0))
            self.assertEqual(store.get_object(layout.static_key("llms_txt")).decode("utf-8"), rendered)
            self.assertEqual(store.get_metadata(layout.static_key("llms_txt")).content_type, layout.CONTENT_TYPE_TEXT)
            self.assertEqual(store.get_metadata(layout.static_key("llms_txt")).cache_control, layout.CACHE_CONTROL_LIVE)
        finally:
            emitter.close()

    def test_custom_public_base_url_from_env(self) -> None:
        rendered = llms_txt.generate_llms_txt(environ={"SN120_PUBLIC_URL": "https://mirror.example.org/"})
        self.assertIn("https://mirror.example.org", rendered)
        self.assertEqual(llms_txt.find_banned_terms(rendered), [])


if __name__ == "__main__":
    unittest.main()
