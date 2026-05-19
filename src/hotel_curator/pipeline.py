from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from dotenv import load_dotenv

from .config import load_yaml_config
from .data import prepare_data
from .labeling import label_sentences_with_llm
from .modeling import train_models_and_predict
from .tiering import aggregate_to_hotel_tiers


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def run_pipeline(
    config_path: str | Path,
    input_csv: str | Path,
    processed_dir: str | Path = "data/processed",
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, pd.DataFrame]:
    load_dotenv(override=True)
    cfg = load_yaml_config(config_path)

    processed_path = Path(processed_dir)
    artifacts_path = Path(artifacts_dir)
    ensure_dirs(processed_path, artifacts_path)

    prepared = prepare_data(
        raw_csv=input_csv,
        text_col_pref=cfg["project"]["review_text_column"],
        rating_col_pref=cfg["project"]["review_rating_column"],
        reviews_per_hotel_bucket=int(cfg["project"]["reviews_per_hotel_bucket"]),
        max_reviews=cfg["project"]["max_reviews"],
    )
    prepared.reviews.to_csv(processed_path / "reviews_prepared.csv", index=False)
    prepared.sentences.to_csv(processed_path / "sentences.csv", index=False)

    llm_labels = label_sentences_with_llm(
        sentences_df=prepared.sentences,
        attributes=cfg["attributes"],
        provider_env=cfg["labeling"].get("provider_env", "LLM_PROVIDER"),
        endpoint_url_env=cfg["labeling"]["endpoint_url_env"],
        api_token_env=cfg["labeling"]["api_token_env"],
        openai_api_key_env=cfg["labeling"].get("openai_api_key_env", "OPENAI_API_KEY"),
        openai_model_env=cfg["labeling"].get("openai_model_env", "OPENAI_MODEL"),
        openai_base_url_env=cfg["labeling"].get("openai_base_url_env", "OPENAI_BASE_URL"),
        api_mode=cfg["labeling"]["api_mode"],
        model=cfg["labeling"].get("model"),
        temperature=float(cfg["labeling"]["temperature"]),
        max_new_tokens=int(cfg["labeling"]["max_new_tokens"]),
        limit_sentences=int(
            cfg["labeling"].get("limit_sentences", cfg["labeling"].get("limit_sentences_per_attribute", 0))
        ),
        timeout_seconds=int(cfg["labeling"]["timeout_seconds"]),
        max_retries=int(cfg["labeling"]["max_retries"]),
        retry_backoff_seconds=float(cfg["labeling"]["retry_backoff_seconds"]),
        fail_on_error=bool(cfg["labeling"]["fail_on_error"]),
        output_csv_path=processed_path / "llm_sentence_labels.csv",
        num_workers=int(cfg["labeling"].get("num_workers", 1)),
    )
    llm_labels.to_csv(processed_path / "llm_sentence_labels.csv", index=False)

    sentence_predictions, model_metrics, trained_models = train_models_and_predict(
        all_sentences=prepared.sentences,
        llm_labels=llm_labels,
        attributes=cfg["attributes"],
        training_cfg=cfg["training"],
    )
    sentence_predictions.to_csv(processed_path / "sentence_predictions.csv", index=False)
    model_metrics.to_csv(processed_path / "model_metrics.csv", index=False)

    hotel_attribute_tiers, evidence = aggregate_to_hotel_tiers(
        sentence_predictions=sentence_predictions,
        tier_cfg=cfg["tiering"],
    )
    hotel_attribute_tiers.to_csv(processed_path / "hotel_attribute_tiers.csv", index=False)
    evidence.to_csv(processed_path / "attribute_evidence.csv", index=False)

    for attr, model in trained_models.items():
        joblib.dump(model, artifacts_path / f"{attr}_sentiment_model.joblib")

    return {
        "reviews": prepared.reviews,
        "sentences": prepared.sentences,
        "llm_labels": llm_labels,
        "sentence_predictions": sentence_predictions,
        "model_metrics": model_metrics,
        "hotel_attribute_tiers": hotel_attribute_tiers,
        "evidence": evidence,
    }
