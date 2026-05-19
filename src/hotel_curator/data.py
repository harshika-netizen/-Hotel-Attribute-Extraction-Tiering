from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .text import sentence_split


@dataclass
class PreparedData:
    reviews: pd.DataFrame
    sentences: pd.DataFrame


def _resolve_column(columns: Iterable[str], preferred: str, fallbacks: list[str]) -> str:
    colset = {c.lower(): c for c in columns}
    if preferred.lower() in colset:
        return colset[preferred.lower()]
    for c in fallbacks:
        if c.lower() in colset:
            return colset[c.lower()]
    raise ValueError(f"Could not find required column. Tried: {[preferred] + fallbacks}")


def load_reviews_csv(path: str | Path, text_col_pref: str, rating_col_pref: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    text_col = _resolve_column(df.columns, text_col_pref, ["review", "text", "content"])
    rating_col = _resolve_column(df.columns, rating_col_pref, ["rating", "score", "stars"])

    out = pd.DataFrame(
        {
            "review_id": np.arange(len(df), dtype=int),
            "review_text": df[text_col].fillna("").astype(str),
            "rating": pd.to_numeric(df[rating_col], errors="coerce"),
        }
    )
    out = out[out["review_text"].str.len() > 0].reset_index(drop=True)
    return out


def assign_pseudo_hotels(reviews: pd.DataFrame, bucket_size: int = 25) -> pd.DataFrame:
    out = reviews.copy()
    # Dataset lacks explicit hotel ids; bucket consecutive rows as pseudo-hotels.
    out["hotel_id"] = (out.index // bucket_size).astype(int).map(lambda x: f"hotel_{x:05d}")
    return out


def explode_sentences(reviews: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for row in reviews.itertuples(index=False):
        sents = sentence_split(row.review_text)
        for sent_idx, sent in enumerate(sents):
            records.append(
                {
                    "review_id": row.review_id,
                    "hotel_id": row.hotel_id,
                    "rating": row.rating,
                    "sentence_id": f"{row.review_id}_{sent_idx}",
                    "sentence": sent,
                }
            )
    return pd.DataFrame.from_records(records)


def prepare_data(
    raw_csv: str | Path,
    text_col_pref: str,
    rating_col_pref: str,
    reviews_per_hotel_bucket: int,
    max_reviews: int | None = None,
) -> PreparedData:
    reviews = load_reviews_csv(raw_csv, text_col_pref, rating_col_pref)
    if max_reviews is not None:
        reviews = reviews.head(max_reviews).copy()
    reviews = assign_pseudo_hotels(reviews, bucket_size=reviews_per_hotel_bucket)
    sentences = explode_sentences(reviews)
    return PreparedData(reviews=reviews, sentences=sentences)

