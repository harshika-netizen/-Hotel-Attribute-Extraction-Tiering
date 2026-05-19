from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm


ATTRIBUTE_HINTS = {
    "room_size": "Extract room size mention if present. Value in square feet if possible.",
    "wifi_quality": "Judge sentiment of Wi-Fi quality.",
    "cleanliness": "Judge sentiment of cleanliness.",
    "location_accessibility": "Judge whether location is convenient for transit/landmarks.",
    "staff_service": "Judge sentiment of staff service.",
}

SENTIMENT_ATTRIBUTES = {"wifi_quality", "cleanliness", "staff_service", "location_accessibility"}


def _canonicalize_attribute_name(name: str) -> str:
    n = (name or "").strip().lower()
    n = n.replace("&", "and")
    n = re.sub(r"[^a-z0-9]+", "_", n).strip("_")
    aliases = {
        "roomsize": "room_size",
        "room_size": "room_size",
        "wifi_quality": "wifi_quality",
        "wifi": "wifi_quality",
        "wi_fi": "wifi_quality",
        "wi_fi_quality": "wifi_quality",
        "cleanliness": "cleanliness",
        "location_accessibility": "location_accessibility",
        "location": "location_accessibility",
        "staff_service": "staff_service",
        "staff": "staff_service",
        "service": "staff_service",
    }
    return aliases.get(n, n)


def build_multi_attribute_prompt(attributes: list[str], sentence: str) -> str:
    attr_lines = []
    for attr in attributes:
        hint = ATTRIBUTE_HINTS.get(attr, "Extract the requested hotel attribute.")
        attr_lines.append(f"- {attr}: {hint}")

    return (
        "You are labeling one sentence from a hotel review.\n"
        "You must label ALL listed attributes in one response.\n\n"
        "Attributes:\n"
        f"{chr(10).join(attr_lines)}\n\n"
        "Return valid JSON only with schema:\n"
        "{\n"
        '  "labels": [\n'
        "    {\n"
        '      "attribute": "<attribute_name>",\n'
        '      "mentioned": <boolean>,\n'
        '      "sentiment": "positive|neutral|negative|unknown",\n'
        '      "value": <number_or_null>,\n'
        '      "confidence": <float_0_to_1>,\n'
        '      "rationale": "<short reason>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Include exactly one label object for each listed attribute and no extra attributes.\n"
        "For room_size, value should be square feet if explicitly stated, otherwise null.\n\n"
        f"Sentence: {sentence}\n"
    )


def _extract_first_json(text: str) -> dict[str, Any]:
    def _strip_fences(s: str) -> str:
        s = s.strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        return s.strip()

    def _balanced_json_candidates(s: str) -> list[str]:
        cands: list[str] = []
        starts = [i for i, ch in enumerate(s) if ch == "{"]
        for start in starts:
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(s)):
                ch = s[i]
                if esc:
                    esc = False
                    continue
                if ch == "\\" and in_str:
                    esc = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        cands.append(s[start : i + 1])
                        break
        return cands

    def _repair_json_string(s: str) -> str:
        s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
        s = re.sub(r",\s*([}\]])", r"\1", s)
        # Common LLM error in arrays: missing comma between objects.
        s = re.sub(r"}\s*{", "},{", s)
        return s

    raw = _strip_fences((text or "").strip())
    if not raw:
        raise ValueError("Empty model output.")

    # Try direct parse first.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Try balanced object candidates with light repairs.
    for cand in _balanced_json_candidates(raw):
        for attempt in (cand, _repair_json_string(cand)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    # Final attempt: repair whole output then parse.
    repaired = _repair_json_string(raw)
    try:
        obj = json.loads(repaired)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse model JSON output after repair. Error: {e}. Output head: {raw[:300]}"
        ) from e

    raise ValueError(f"No JSON object found in model output: {raw[:300]}")


@dataclass
class HFEndpointClient:
    endpoint_url: str
    api_token: str
    api_mode: str = "tgi"
    model: str | None = None
    temperature: float = 0.1
    max_new_tokens: int = 220
    timeout_seconds: int = 60
    max_retries: int = 2
    retry_backoff_seconds: float = 1.5

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }

    def generate(self, prompt: str) -> str:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.api_mode == "openai_compatible":
                    url = self.endpoint_url.rstrip("/")
                    if not url.endswith("/chat/completions"):
                        if url.endswith("/v1"):
                            url = url + "/chat/completions"
                        else:
                            url = url + "/v1/chat/completions"
                    if not self.model:
                        raise RuntimeError("OpenAI-compatible mode requires a non-empty model id.")
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "You return strict JSON."},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": self.temperature,
                        "max_tokens": self.max_new_tokens,
                    }
                    r = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout_seconds)
                    r.raise_for_status()
                    data = r.json()
                    return data["choices"][0]["message"]["content"]

                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "temperature": self.temperature,
                        "max_new_tokens": self.max_new_tokens,
                        "return_full_text": False,
                    },
                }
                r = requests.post(
                    self.endpoint_url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                r.raise_for_status()
                data = r.json()
                if isinstance(data, list) and len(data) > 0:
                    obj = data[0]
                    if isinstance(obj, dict) and "generated_text" in obj:
                        return obj["generated_text"]
                if isinstance(data, dict) and "generated_text" in data:
                    return data["generated_text"]
                return json.dumps(data)
            except requests.HTTPError as e:
                body = ""
                if e.response is not None:
                    body = (e.response.text or "")[:300]
                    msg = f"HTTP {e.response.status_code} from HF endpoint. Body: {body}"
                else:
                    msg = "HTTP error from HF endpoint with no response body."
                last_err = RuntimeError(msg)
            except Exception as e:  # includes timeout/json errors
                last_err = e

            if attempt < self.max_retries:
                time.sleep(self.retry_backoff_seconds * (attempt + 1))
        raise RuntimeError(f"HF generation failed after retries: {last_err}") from last_err


@dataclass
class OpenAIClient:
    api_key: str
    model: str
    base_url: str = "https://api.openai.com"
    temperature: float = 0.1
    max_new_tokens: int = 220
    timeout_seconds: int = 60
    max_retries: int = 2
    retry_backoff_seconds: float = 1.5

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _chat_completions_url(self) -> str:
        url = self.base_url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url
        if url.endswith("/v1"):
            return url + "/chat/completions"
        return url + "/v1/chat/completions"

    def generate(self, prompt: str) -> str:
        last_err: Exception | None = None
        url = self._chat_completions_url()
        for attempt in range(self.max_retries + 1):
            try:
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": "You return strict JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": self.temperature,
                    "max_tokens": self.max_new_tokens,
                }
                r = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout_seconds)
                r.raise_for_status()
                data = r.json()
                return data["choices"][0]["message"]["content"]
            except requests.HTTPError as e:
                body = ""
                if e.response is not None:
                    body = (e.response.text or "")[:300]
                    msg = f"HTTP {e.response.status_code} from OpenAI endpoint. Body: {body}"
                else:
                    msg = "HTTP error from OpenAI endpoint with no response body."
                last_err = RuntimeError(msg)
            except Exception as e:
                last_err = e

            if attempt < self.max_retries:
                time.sleep(self.retry_backoff_seconds * (attempt + 1))
        raise RuntimeError(f"OpenAI generation failed after retries: {last_err}") from last_err


def _validate_endpoint_config(endpoint_url: str, api_mode: str, model: str | None) -> None:
    endpoint_lower = endpoint_url.lower()
    if "router.huggingface.co" in endpoint_lower and api_mode != "openai_compatible":
        raise RuntimeError(
            "HF Router URL detected. Set labeling.api_mode='openai_compatible' in configs/pipeline.yaml."
        )
    if api_mode == "openai_compatible" and not (model or "").strip():
        raise RuntimeError(
            "labeling.model is required when api_mode='openai_compatible' "
            "(example: meta-llama/Meta-Llama-3.1-8B-Instruct)."
        )


def _validate_provider_env_keys(
    endpoint_url_env: str,
    api_token_env: str,
    openai_api_key_env: str,
    openai_model_env: str,
) -> None:
    if endpoint_url_env.lower().startswith("http"):
        raise RuntimeError(
            f"labeling.endpoint_url_env must be an env var name (e.g., HF_ENDPOINT_URL), got '{endpoint_url_env}'."
        )
    if api_token_env.startswith("hf_"):
        raise RuntimeError(
            f"labeling.api_token_env must be an env var name (e.g., HF_API_TOKEN), got '{api_token_env}'."
        )
    if openai_api_key_env.startswith("sk-"):
        raise RuntimeError(
            f"labeling.openai_api_key_env must be an env var name (e.g., OPENAI_API_KEY), got '{openai_api_key_env}'."
        )
    if "/" in openai_model_env or openai_model_env.strip() == "":
        raise RuntimeError(
            "labeling.openai_model_env must be an env var name (e.g., OPENAI_MODEL), not a model id."
        )


def _normalize_label(attribute: str, label: dict[str, Any]) -> dict[str, Any]:
    sentiment = str(label.get("sentiment", "unknown")).lower().strip()
    if sentiment not in {"positive", "neutral", "negative", "unknown"}:
        sentiment = "unknown"
    mentioned = bool(label.get("mentioned", False))
    value = label.get("value", None)
    conf = label.get("confidence", 0.0)
    try:
        conf = float(conf)
    except Exception:
        conf = 0.0
    conf = min(1.0, max(0.0, conf))

    if attribute in SENTIMENT_ATTRIBUTES and sentiment == "unknown":
        sentiment = "neutral"
    if attribute != "room_size":
        value = None

    return {
        "attribute": attribute,
        "mentioned": mentioned,
        "sentiment": sentiment,
        "value": value,
        "confidence": conf,
        "rationale": str(label.get("rationale", ""))[:240],
    }


def _normalize_multi_label_output(attributes: list[str], payload: dict[str, Any]) -> list[dict[str, Any]]:
    attr_to_payload: dict[str, dict[str, Any]] = {}

    labels = payload.get("labels")
    if isinstance(labels, list):
        for item in labels:
            if isinstance(item, dict):
                attr = _canonicalize_attribute_name(
                    str(item.get("attribute", item.get("attribute_name", item.get("name", ""))))
                )
                if attr:
                    attr_to_payload[attr] = item
    elif isinstance(labels, dict):
        for raw_attr, item in labels.items():
            if isinstance(item, dict):
                attr_to_payload[_canonicalize_attribute_name(str(raw_attr))] = item
    else:
        # Alternate shape: payload itself is one label object.
        single_attr = _canonicalize_attribute_name(
            str(payload.get("attribute", payload.get("attribute_name", payload.get("name", ""))))
        )
        if single_attr:
            attr_to_payload[single_attr] = payload
        # Alternate shape: payload is dict keyed by attribute.
        for attr in attributes:
            item = payload.get(attr)
            if isinstance(item, dict):
                attr_to_payload[attr] = item

    out: list[dict[str, Any]] = []
    for attr in attributes:
        item = attr_to_payload.get(
            attr,
            {
                "mentioned": False,
                "sentiment": "unknown",
                "value": None,
                "confidence": 0.0,
                "rationale": "missing_attribute_in_response",
            },
        )
        out.append(_normalize_label(attr, item))
    return out


def build_labeling_client(
    provider_env: str,
    endpoint_url_env: str,
    api_token_env: str,
    openai_api_key_env: str,
    openai_model_env: str,
    openai_base_url_env: str,
    api_mode: str,
    model: str | None,
    temperature: float,
    max_new_tokens: int,
    timeout_seconds: int,
    max_retries: int,
    retry_backoff_seconds: float,
) -> HFEndpointClient | OpenAIClient:
    _validate_provider_env_keys(endpoint_url_env, api_token_env, openai_api_key_env, openai_model_env)
    provider = os.getenv(provider_env, "huggingface").strip().lower()
    if provider not in {"huggingface", "openai"}:
        raise RuntimeError(
            f"Unsupported provider '{provider}'. Set {provider_env}=huggingface or openai."
        )

    if provider == "huggingface":
        endpoint_url = os.getenv(endpoint_url_env, "").strip()
        api_token = os.getenv(api_token_env, "").strip()
        if not endpoint_url or not api_token:
            raise RuntimeError(
                f"Missing endpoint/token environment variables: {endpoint_url_env}, {api_token_env}."
            )
        _validate_endpoint_config(endpoint_url, api_mode, model)
        return HFEndpointClient(
            endpoint_url=endpoint_url,
            api_token=api_token,
            api_mode=api_mode,
            model=model,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

    openai_api_key = os.getenv(openai_api_key_env, "").strip()
    openai_model = os.getenv(openai_model_env, "").strip()
    openai_base_url = os.getenv(openai_base_url_env, "https://api.openai.com").strip()
    if not openai_api_key or not openai_model:
        raise RuntimeError(
            f"Missing OpenAI environment variables: {openai_api_key_env}, {openai_model_env}."
        )
    return OpenAIClient(
        api_key=openai_api_key,
        model=openai_model,
        base_url=openai_base_url,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )


def infer_sentence_labels(
    sentence: str,
    attributes: list[str],
    provider_env: str,
    endpoint_url_env: str,
    api_token_env: str,
    openai_api_key_env: str,
    openai_model_env: str,
    openai_base_url_env: str,
    api_mode: str,
    model: str | None,
    temperature: float,
    max_new_tokens: int,
    timeout_seconds: int,
    max_retries: int,
    retry_backoff_seconds: float,
) -> list[dict[str, Any]]:
    client = build_labeling_client(
        provider_env=provider_env,
        endpoint_url_env=endpoint_url_env,
        api_token_env=api_token_env,
        openai_api_key_env=openai_api_key_env,
        openai_model_env=openai_model_env,
        openai_base_url_env=openai_base_url_env,
        api_mode=api_mode,
        model=model,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    prompt = build_multi_attribute_prompt(attributes, sentence)
    raw = client.generate(prompt)
    parsed = _extract_first_json(raw)
    normalized = _normalize_multi_label_output(attributes, parsed)
    missing_count = sum(1 for x in normalized if x.get("rationale") == "missing_attribute_in_response")
    if missing_count == len(attributes):
        raise RuntimeError(
            "Model returned no usable attribute labels for this sentence. "
            f"Response head: {raw[:240]}"
        )
    return normalized


def label_sentences_with_llm(
    sentences_df: pd.DataFrame,
    attributes: list[str],
    provider_env: str,
    endpoint_url_env: str,
    api_token_env: str,
    openai_api_key_env: str,
    openai_model_env: str,
    openai_base_url_env: str,
    api_mode: str,
    temperature: float,
    max_new_tokens: int,
    limit_sentences: int,
    model: str | None = None,
    timeout_seconds: int = 60,
    max_retries: int = 2,
    retry_backoff_seconds: float = 1.5,
    fail_on_error: bool = True,
    output_csv_path: str | Path | None = None,
    num_workers: int = 1,
) -> pd.DataFrame:
    if num_workers < 1:
        raise RuntimeError(f"num_workers must be >= 1, got {num_workers}.")
    client = build_labeling_client(
        provider_env=provider_env,
        endpoint_url_env=endpoint_url_env,
        api_token_env=api_token_env,
        openai_api_key_env=openai_api_key_env,
        openai_model_env=openai_model_env,
        openai_base_url_env=openai_base_url_env,
        api_mode=api_mode,
        model=model,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )

    rows_all: list[dict[str, Any]] = []
    base = sentences_df.copy()
    limit_n = int(limit_sentences) if limit_sentences else 0
    if limit_n:
        base = base.head(limit_n).copy()
    if not attributes:
        raise RuntimeError("No attributes configured for labeling.")

    # Fail early before long runs.
    preflight_prompt = build_multi_attribute_prompt(
        attributes,
        "The Wi-Fi was fast and reliable and the staff were very helpful.",
    )
    preflight_obj = _extract_first_json(client.generate(preflight_prompt))
    _ = _normalize_multi_label_output(attributes, preflight_obj)

    header_written = False
    output_path: Path | None = None
    if output_csv_path is not None:
        output_path = Path(output_csv_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            output_path.unlink()

    def infer_one(sentence: str) -> list[dict[str, Any]]:
        prompt = build_multi_attribute_prompt(attributes, sentence)
        raw = client.generate(prompt)
        parsed = _extract_first_json(raw)
        normalized = _normalize_multi_label_output(attributes, parsed)
        missing_count = sum(1 for x in normalized if x.get("rationale") == "missing_attribute_in_response")
        if missing_count == len(attributes):
            raise RuntimeError(
                "Model returned no usable attribute labels for this sentence. "
                f"Response head: {raw[:240]}"
            )
        return normalized

    it_rows = list(base.itertuples(index=False))
    if num_workers == 1:
        for row in tqdm(it_rows, total=len(it_rows), desc="Labeling:all_attributes"):
            try:
                normalized_list = infer_one(row.sentence)
            except Exception as e:
                context = (
                    f"LLM labeling failed at sentence_id='{row.sentence_id}', "
                    f"review_id='{row.review_id}': {e}"
                )
                if fail_on_error:
                    raise RuntimeError(context) from e
                normalized_list = [
                    {
                        "attribute": attr,
                        "mentioned": False,
                        "sentiment": "unknown",
                        "value": None,
                        "confidence": 0.0,
                        "rationale": f"label_error:{type(e).__name__}",
                    }
                    for attr in attributes
                ]

            for normalized in normalized_list:
                out_row = {
                    "sentence_id": row.sentence_id,
                    "review_id": row.review_id,
                    "hotel_id": row.hotel_id,
                    "sentence": row.sentence,
                    **normalized,
                }
                rows_all.append(out_row)
                if output_path is not None:
                    pd.DataFrame([out_row]).to_csv(
                        output_path,
                        mode="a",
                        index=False,
                        header=not header_written,
                    )
                    header_written = True
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_row = {executor.submit(infer_one, row.sentence): row for row in it_rows}
            for future in tqdm(
                as_completed(future_to_row),
                total=len(future_to_row),
                desc="Labeling:all_attributes",
            ):
                row = future_to_row[future]
                try:
                    normalized_list = future.result()
                except Exception as e:
                    context = (
                        f"LLM labeling failed at sentence_id='{row.sentence_id}', "
                        f"review_id='{row.review_id}': {e}"
                    )
                    if fail_on_error:
                        for f in future_to_row:
                            f.cancel()
                        raise RuntimeError(context) from e
                    normalized_list = [
                        {
                            "attribute": attr,
                            "mentioned": False,
                            "sentiment": "unknown",
                            "value": None,
                            "confidence": 0.0,
                            "rationale": f"label_error:{type(e).__name__}",
                        }
                        for attr in attributes
                    ]

                for normalized in normalized_list:
                    out_row = {
                        "sentence_id": row.sentence_id,
                        "review_id": row.review_id,
                        "hotel_id": row.hotel_id,
                        "sentence": row.sentence,
                        **normalized,
                    }
                    rows_all.append(out_row)
                    if output_path is not None:
                        pd.DataFrame([out_row]).to_csv(
                            output_path,
                            mode="a",
                            index=False,
                            header=not header_written,
                        )
                        header_written = True

    return pd.DataFrame(rows_all)
