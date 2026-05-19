from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


SENTIMENT_SCORE = {
    "positive": 1.0,
    "neutral": 0.5,
    "negative": 0.0,
    "unknown": np.nan,
}


def _score_to_tier(score: float, thresholds: dict[str, float]) -> str:
    if score >= thresholds["elite"]:
        return "Elite"
    if score >= thresholds["superior"]:
        return "Superior"
    if score >= thresholds["premium"]:
        return "Premium"
    return "Fail"


def aggregate_to_hotel_tiers(
    sentence_predictions: pd.DataFrame,
    tier_cfg: dict[str, Any],
    top_k_evidence: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_evidence = int(tier_cfg["min_evidence_sentences"])
    contradiction_threshold = float(tier_cfg["contradiction_threshold"])

    attr_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []

    for (hotel_id, attribute), grp in sentence_predictions.groupby(["hotel_id", "attribute"]):
        mentioned = grp[grp["mentioned"]].copy()
        evidence_n = len(mentioned)
        low_evidence = evidence_n < min_evidence

        contradiction = 0.0
        tier = "Fail"
        score = np.nan
        reason = ""

        if attribute == "room_size":
            size_vals = pd.to_numeric(mentioned["value_pred"], errors="coerce").dropna()
            if len(size_vals) > 0:
                score = float(size_vals.mean())
                tier = _score_to_tier(score, tier_cfg["tiers"]["room_size"])
                reason = f"avg_room_size_sqft={score:.1f}"
            else:
                reason = "no_room_size_mentions"
        else:
            sent_scores = mentioned["sentiment_pred"].map(SENTIMENT_SCORE).dropna()
            if len(sent_scores) > 0:
                score = float(sent_scores.mean())
                pos = (mentioned["sentiment_pred"] == "positive").sum()
                neg = (mentioned["sentiment_pred"] == "negative").sum()
                if (pos + neg) > 0:
                    contradiction = min(pos, neg) / (pos + neg)
                tier = _score_to_tier(score, tier_cfg["tiers"]["sentiment"])
                reason = f"sentiment_mean={score:.3f}"
            else:
                reason = "no_sentiment_mentions"

        if contradiction > contradiction_threshold:
            tier = "Premium" if tier in {"Elite", "Superior"} else tier
            reason += f"; contradiction={contradiction:.2f}"

        if low_evidence:
            tier = "Fail"
            reason += "; low_evidence"

        attr_rows.append(
            {
                "hotel_id": hotel_id,
                "attribute": attribute,
                "tier": tier,
                "score": score,
                "evidence_sentences": evidence_n,
                "contradiction_ratio": contradiction,
                "low_evidence": low_evidence,
                "reason": reason,
            }
        )

        if evidence_n > 0:
            ev = mentioned.sort_values("confidence_pred", ascending=False).head(top_k_evidence)
            for r in ev.itertuples(index=False):
                evidence_rows.append(
                    {
                        "hotel_id": hotel_id,
                        "attribute": attribute,
                        "sentence_id": r.sentence_id,
                        "sentence": r.sentence,
                        "sentiment_pred": r.sentiment_pred,
                        "value_pred": r.value_pred,
                        "confidence_pred": r.confidence_pred,
                    }
                )

    return pd.DataFrame(attr_rows), pd.DataFrame(evidence_rows)

