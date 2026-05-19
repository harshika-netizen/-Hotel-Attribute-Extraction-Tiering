from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hotel_curator.config import load_yaml_config  # noqa: E402
from hotel_curator.labeling import infer_sentence_labels  # noqa: E402
from hotel_curator.modeling import predict_sentence_attributes  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-sentence inference for all hotel attributes.")
    parser.add_argument(
        "--sentence",
        type=str,
        default=None,
        help="Sentence to test. If omitted, the script prompts for input.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "pipeline.yaml"),
        help="Path to pipeline yaml config.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(ROOT / "artifacts"),
        help="Directory containing trained model artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(override=True)
    cfg = load_yaml_config(args.config)

    sentence = args.sentence.strip() if args.sentence else input("Enter sentence: ").strip()
    if not sentence:
        raise SystemExit("Sentence is required.")

    attributes = cfg["attributes"]
    llm_outputs = infer_sentence_labels(
        sentence=sentence,
        attributes=attributes,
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
        timeout_seconds=int(cfg["labeling"]["timeout_seconds"]),
        max_retries=int(cfg["labeling"]["max_retries"]),
        retry_backoff_seconds=float(cfg["labeling"]["retry_backoff_seconds"]),
    )
    model_outputs = predict_sentence_attributes(
        sentence=sentence,
        attributes=attributes,
        artifacts_dir=args.artifacts_dir,
    )

    llm_by_attr = {row["attribute"]: row for row in llm_outputs}
    model_by_attr = {row["attribute"]: row for row in model_outputs}

    merged = []
    for attribute in attributes:
        merged.append(
            {
                "attribute": attribute,
                "llm": llm_by_attr.get(attribute),
                "model": model_by_attr.get(attribute),
            }
        )

    result = {
        "sentence": sentence,
        "provider": os.getenv(cfg["labeling"].get("provider_env", "LLM_PROVIDER"), "huggingface"),
        "attributes": merged,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
