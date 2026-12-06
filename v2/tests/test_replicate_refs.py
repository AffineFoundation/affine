"""Every reference to a section of REPLICATE.md in llms.txt and the miner README names a section that exists.

llms.txt cites REPLICATE.md by heading and by GitHub anchor on branch ``v2``. This test parses each such reference in
the rendered text (SPRT mode and both SPRT-off worlds) and checks it against the headings of ``v2/REPLICATE.md``: a
quoted heading must be a heading, an anchor must be the GitHub slug of a heading, and a bare section number must be
the number of a ``## N.`` heading. The section numbers that llms.txt cites of itself must be its own headings.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sn120_v2 import layout
from sn120_v2.controller import HeadPublish
from sn120_v2.headchain import ChainWriter
from sn120_v2.publisher import REPLICATE_URL, StorePublisher
from sn120_v2.sim import SimWorld, sim_params

from test_sprt import sprt_world

V2 = Path(__file__).resolve().parents[1]
REPLICATE = V2 / "REPLICATE.md"


def slug(heading: str) -> str:
    """The anchor GitHub gives a Markdown heading: lower case, punctuation dropped, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def headings(text: str) -> list[str]:
    body = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)  # a '#' line inside a code block is no heading
    return [line.lstrip("#").strip() for line in body.splitlines() if re.match(r"#{1,6} ", line)]


TITLES = headings(REPLICATE.read_text())
ANCHORS = {slug(title) for title in TITLES}
NUMBERS = {int(m.group(1)) for title in TITLES if (m := re.match(r"(\d+)\. ", title))}


def replicate_refs(text: str) -> dict[str, list[str]]:
    """The REPLICATE.md references of one text: quoted headings, anchors and bare section numbers."""
    flat = " ".join(text.split())
    numbers = []
    for first, last in re.findall(r"REPLICATE\.md sections? (\d+)(?:\s*(?:-|to|and)\s*(\d+))?", flat):
        numbers += [str(n) for n in range(int(first), int(last or first) + 1)]
    return {
        "titles": re.findall(r'REPLICATE\.md`?,? sections? "([^"]+)"', flat),
        "anchors": re.findall(r"REPLICATE\.md#([\w-]+)", flat),
        "numbers": numbers,
        "urls": re.findall(r"(https://github\.com/\S*?REPLICATE\.md)#", flat),
    }


def missing(refs: dict[str, list[str]]) -> list[str]:
    bad = [f'title "{t}"' for t in refs["titles"] if t not in TITLES]
    bad += [f"#{a}" for a in refs["anchors"] if a not in ANCHORS]
    bad += [f"section {n}" for n in refs["numbers"] if int(n) not in NUMBERS]
    bad += [f"url {u}" for u in refs["urls"] if u != REPLICATE_URL]
    return bad


def rendered(tmp_path: Path) -> dict[str, str]:
    world = sprt_world(tmp_path / "sprt")
    for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
        world.register(uid, quality)
    world.round()
    world.round()
    texts = {"sprt": world.store.get(layout.LLMS_TXT).decode()}
    for n, changes in enumerate(({}, {"confirm_next_round": True, "merge_after_confirm": True, "z_crown": 1.5})):
        world = SimWorld(tmp_path / f"off{n}", sim_params(crown_gate="argmax_symmetric", batch_cap=6, **changes))
        world.controller.publisher = StorePublisher(world.store, "https://files.example")
        world.controller.head = HeadPublish(chain=ChainWriter(world.store))
        for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
            world.register(uid, quality)
        for _ in range(3):
            world.round()
        texts[f"off{n}"] = world.store.get(layout.LLMS_TXT).decode()
    return texts


def test_slug_matches_github():
    assert slug("7. Reconstruct the official gate draw") == "7-reconstruct-the-official-gate-draw"
    assert slug("4. The report of `run`") == "4-the-report-of-run"
    assert slug("The live crown rule: SPRT running score") == "the-live-crown-rule-sprt-running-score"
    assert slug("History: the rule before 2026-12-05T22:21Z") == "history-the-rule-before-2026-12-05t2221z"


def test_the_parser_finds_a_bad_reference():
    assert missing(replicate_refs('see REPLICATE.md section "7. Nope"')) == ['title "7. Nope"']
    assert missing(replicate_refs("REPLICATE.md sections 11-12")) == ["section 12"]
    assert missing(replicate_refs(f"{REPLICATE_URL}#no-such-heading")) == ["#no-such-heading"]


def test_every_replicate_reference_of_llms_txt_exists(tmp_path):
    for mode, text in rendered(tmp_path).items():
        refs = replicate_refs(text)
        assert missing(refs) == [], mode
        # The cited sections: the gate-draw recipe and the local-z estimator, each by heading and by anchor.
        assert {"7. Reconstruct the official gate draw", "8. Why a local z overstates the official result"} <= set(refs["titles"]), mode
        assert {"7-reconstruct-the-official-gate-draw", "8-why-a-local-z-overstates-the-official-result"} <= set(refs["anchors"]), mode
        assert len(refs["titles"]) == len(refs["anchors"]) >= 4, mode
        assert not re.search(r"REPLICATE\.md sections? \d", " ".join(text.split())), f"{mode}: a bare section number"
        # The section numbers llms.txt cites of itself are its own '## N.' headings.
        own = {int(n) for n in re.findall(r"^## (\d+)\. ", text, flags=re.M)}
        flat = " ".join(text.split())
        cited = {int(n) for before, n in re.findall(r"(\S+) sections? (\d+)", flat) if not before.endswith((".md", ".md`"))}
        assert cited and cited <= own, (mode, sorted(cited - own))


def test_the_cited_sections_hold_what_llms_txt_says():
    text = REPLICATE.read_text()
    draw = text.split("## 7. Reconstruct the official gate draw", 1)[1].split("\n## ", 1)[0]
    local_z = text.split("## 8. Why a local z overstates the official result", 1)[1].split("\n## ", 1)[0]
    assert "draw_from_masses" in draw and "excluded_training_prompts" in draw and "r000221" in draw
    assert "shrinkage" in local_z and "judging.estimate" in local_z and "sprt step" in local_z


@pytest.mark.parametrize("doc", ["miner/README.md", "README.md"])
def test_markdown_links_to_replicate_have_real_anchors(doc):
    path = V2 / doc
    if not path.exists():
        pytest.skip(f"{doc} is absent")
    text = path.read_text()
    links = re.findall(r"\]\(([^)\s]*REPLICATE\.md)(?:#([\w-]+))?\)", text)
    for target, anchor in links:
        assert target.startswith("http") or (path.parent / target).resolve() == REPLICATE.resolve(), target
        assert not anchor or anchor in ANCHORS, anchor
    assert missing(replicate_refs(text)) == []
