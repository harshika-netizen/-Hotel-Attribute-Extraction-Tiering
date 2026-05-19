from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


KEYWORDS = {
    "wifi_quality": ["wifi", "wi-fi", "internet", "connection", "network"],
    "cleanliness": ["clean", "dirty", "hygiene", "smell", "stain", "dust"],
    "location_accessibility": ["location", "walk", "metro", "station", "airport", "downtown", "transit"],
    "staff_service": ["staff", "service", "reception", "front desk", "manager", "helpful", "rude"],
}

ROOM_SIZE_RE = re.compile(
    r"(?P<val>\d{2,4}(?:\.\d+)?)\s*(?P<unit>sq\.?\s*ft|square feet|ft2|sqm|m2|sq\.?\s*m)\b",
    flags=re.IGNORECASE,
)


@dataclass
class AttributeModelResult:
    attribute: str
    model: Pipeline | None
    metrics: dict[str, Any]
    trained_samples: int


def keyword_mentioned(sentence: str, attribute: str) -> bool:
    kws = KEYWORDS.get(attribute, [])
    s = sentence.lower()
    return any(k in s for k in kws)


def extract_room_size_sqft(sentence: str) -> float | None:
    m = ROOM_SIZE_RE.search(sentence)
    if not m:
        return None
    val = float(m.group("val"))
    unit = m.group("unit").lower()
    if "sqm" in unit or "m2" in unit or "sq. m" in unit:
        val = val * 10.7639
    return val


def _train_sentiment_model(
    df: pd.DataFrame,
    test_size: float,
    max_features: int,
    ngram_range: tuple[int, int],
) -> tuple[Pipeline, dict[str, Any]]:
    x_train, x_test, y_train, y_test = train_test_split(
        df["sentence"],
        df["sentiment"],
        test_size=test_size,
        random_state=42,
        stratify=df["sentiment"] if df["sentiment"].nunique() > 1 else None,
    )
    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": report.get("accuracy", 0.0),
        "macro_f1": report.get("macro avg", {}).get("f1-score", 0.0),
        "weighted_f1": report.get("weighted avg", {}).get("f1-score", 0.0),
    }
    return model, metrics


def train_models_and_predict(
    all_sentences: pd.DataFrame,
    llm_labels: pd.DataFrame,
    attributes: list[str],
    training_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Pipeline]]:
    results: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}

    test_size = float(training_cfg["test_size"])
    min_samples = int(training_cfg["min_samples_per_attribute"])
    max_features = int(training_cfg["max_features"])
    ngram_range = tuple(training_cfg["ngram_range"])

    sentence_base = all_sentences[["sentence_id", "review_id", "hotel_id", "sentence"]].copy()

    for attribute in attributes:
        if attribute == "room_size":
            for row in sentence_base.itertuples(index=False):
                val = extract_room_size_sqft(row.sentence)
                mentioned = val is not None
                results.append(
                    {
                        "sentence_id": row.sentence_id,
                        "review_id": row.review_id,
                        "hotel_id": row.hotel_id,
                        "sentence": row.sentence,
                        "attribute": "room_size",
                        "mentioned": mentioned,
                        "sentiment_pred": "unknown",
                        "value_pred": val,
                        "confidence_pred": 1.0 if mentioned else 0.0,
                        "prediction_source": "regex",
                    }
                )
            metrics_rows.append(
                {
                    "attribute": "room_size",
                    "trained_samples": 0,
                    "accuracy": None,
                    "macro_f1": None,
                    "weighted_f1": None,
                }
            )
            continue

        attr_labels = llm_labels[llm_labels["attribute"] == attribute].copy()
        usable = attr_labels[
            (attr_labels["sentiment"].isin(["positive", "neutral", "negative"])) & (attr_labels["mentioned"])
        ].copy()

        model: Pipeline | None = None
        model_metrics: dict[str, Any] = {"accuracy": None, "macro_f1": None, "weighted_f1": None}
        if len(usable) >= min_samples and usable["sentiment"].nunique() >= 2:
            model, model_metrics = _train_sentiment_model(
                usable,
                test_size=test_size,
                max_features=max_features,
                ngram_range=ngram_range,
            )
            trained_models[attribute] = model

        metrics_rows.append(
            {
                "attribute": attribute,
                "trained_samples": int(len(usable)),
                "accuracy": model_metrics["accuracy"],
                "macro_f1": model_metrics["macro_f1"],
                "weighted_f1": model_metrics["weighted_f1"],
            }
        )

        if model is not None:
            probs = model.predict_proba(sentence_base["sentence"])
            classes = model.classes_
            idx = probs.argmax(axis=1)
            pred_labels = classes[idx]
            conf = probs.max(axis=1)
            mentioned_flags = sentence_base["sentence"].map(lambda s: keyword_mentioned(s, attribute)).to_numpy()
            for i, row in enumerate(sentence_base.itertuples(index=False)):
                results.append(
                    {
                        "sentence_id": row.sentence_id,
                        "review_id": row.review_id,
                        "hotel_id": row.hotel_id,
                        "sentence": row.sentence,
                        "attribute": attribute,
                        "mentioned": bool(mentioned_flags[i]),
                        "sentiment_pred": str(pred_labels[i]) if mentioned_flags[i] else "unknown",
                        "value_pred": None,
                        "confidence_pred": float(conf[i]) if mentioned_flags[i] else 0.0,
                        "prediction_source": "model",
                    }
                )
        else:
            lookup = attr_labels.set_index("sentence_id").to_dict(orient="index")
            for row in sentence_base.itertuples(index=False):
                existing = lookup.get(row.sentence_id)
                if existing is not None:
                    mentioned = bool(existing["mentioned"])
                    sentiment = existing["sentiment"] if mentioned else "unknown"
                    conf = float(existing["confidence"])
                    source = "llm_label"
                else:
                    mentioned = keyword_mentioned(row.sentence, attribute)
                    sentiment = "neutral" if mentioned else "unknown"
                    conf = 0.3 if mentioned else 0.0
                    source = "keyword_fallback"
                results.append(
                    {
                        "sentence_id": row.sentence_id,
                        "review_id": row.review_id,
                        "hotel_id": row.hotel_id,
                        "sentence": row.sentence,
                        "attribute": attribute,
                        "mentioned": mentioned,
                        "sentiment_pred": sentiment,
                        "value_pred": None,
                        "confidence_pred": conf,
                        "prediction_source": source,
                    }
                )

    preds = pd.DataFrame(results)
    metrics = pd.DataFrame(metrics_rows)
    return preds, metrics, trained_models


def predict_sentence_attributes(
    sentence: str,
    attributes: list[str],
    artifacts_dir: str | Path,
) -> list[dict[str, Any]]:
    artifacts_path = Path(artifacts_dir)
    outputs: list[dict[str, Any]] = []

    for attribute in attributes:
        if attribute == "room_size":
            value = extract_room_size_sqft(sentence)
            outputs.append(
                {
                    "attribute": attribute,
                    "mentioned": value is not None,
                    "sentiment_pred": "unknown",
                    "value_pred": value,
                    "confidence_pred": 1.0 if value is not None else 0.0,
                    "prediction_source": "regex",
                }
            )
            continue

        model_path = artifacts_path / f"{attribute}_sentiment_model.joblib"
        mentioned = keyword_mentioned(sentence, attribute)
        if model_path.exists():
            model = joblib.load(model_path)
            probs = model.predict_proba([sentence])[0]
            classes = model.classes_
            idx = int(np.argmax(probs))
            outputs.append(
                {
                    "attribute": attribute,
                    "mentioned": bool(mentioned),
                    "sentiment_pred": str(classes[idx]) if mentioned else "unknown",
                    "value_pred": None,
                    "confidence_pred": float(probs[idx]) if mentioned else 0.0,
                    "prediction_source": "model",
                }
            )
        else:
            outputs.append(
                {
                    "attribute": attribute,
                    "mentioned": bool(mentioned),
                    "sentiment_pred": "neutral" if mentioned else "unknown",
                    "value_pred": None,
                    "confidence_pred": 0.3 if mentioned else 0.0,
                    "prediction_source": "keyword_fallback",
                }
            )

    return outputs
