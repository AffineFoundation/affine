"""Outcome guards reuse the production pass/cap/cover/anchor predicates."""
from __future__ import annotations

from ..judging import cap_hit_ok, cover_ok, score_entry, with_anchor_check
from ..params import Params


class GuardPolicy:
    def __init__(self, params: Params, *, min_draws: int):
        self.params = params
        self.min_draws = min_draws

    def evaluate(self, seat_codes: list[str], king_codes: list[tuple[str, str]], anchors: list[bool],
                 *, recite_share: float = 0.0, kl=None) -> tuple[bool, list[str], dict]:
        n = len(seat_codes)
        if not n or len(king_codes) != n or len(anchors) != n:
            raise ValueError("guard streams must be paired")
        king = tuple(code[0] for code in king_codes) + tuple(code[1] for code in king_codes)
        weights = (1.0,) * n
        score = score_entry(weights, king, seat_codes, self.params, n_total=None)
        positions = [i for i, anchor in enumerate(anchors) if anchor]
        score = with_anchor_check(score, positions, king, seat_codes, self.params)
        reasons = []
        if n < self.min_draws:
            reasons.append(f"minimum draws: {n} < {self.min_draws}")
        if not cover_ok(seat_codes, n, self.params):
            reasons.append("cover")
        if not score.eligible:
            reasons.extend(reason for reason in score.reasons if "full draw" not in reason and "the rule needs" not in reason and "delta" not in reason and "z " not in reason)
        if recite_share > self.params.recite_max_share > 0:
            reasons.append("recitation_share")
        if self.params.kl_floor_on:
            if kl is None:
                reasons.append("kl_missing")
            elif kl.get("kl_seq", 0.0) < self.params.min_kl_seq or kl.get("kl_tok", 0.0) < self.params.min_kl_tok:
                reasons.append("kl_floor")
            elif self.params.max_kl_tok > 0 and kl.get("kl_tok", 0.0) > self.params.max_kl_tok:
                reasons.append("kl_ceiling")
        if self.params.max_output_tokens <= 0:
            reasons.append("gen_cap")
        return not reasons, reasons, {"delta": score.delta, "se": score.se, "z": score.z,
                                      "cap_rate": score.cap_rate, "cover": score.cover,
                                      "anchor_check": score.anchor_check, "anchor_z": score.anchor_z,
                                      "recite_share": recite_share}
