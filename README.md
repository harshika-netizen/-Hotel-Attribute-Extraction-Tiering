# Hotel Curator Assignment (End-to-End)

This repo implements an end-to-end baseline for:
1. Sentence extraction from hotel reviews.
2. LLM-based weak labeling via Hugging Face Endpoint or OpenAI API.
3. Sentiment model training per attribute.
4. Hotel-level tier assignment with evidence sentences.

## Implemented Attribute Set
- `room_size` (numeric extraction)
- `wifi_quality` (sentiment)
- `cleanliness` (sentiment)
- `location_accessibility` (sentiment/factual proxy)
- `staff_service` (sentiment)

## Project Structure
```
configs/pipeline.yaml
scripts/run_pipeline.py
src/hotel_curator/
  config.py
  data.py
  labeling.py
  modeling.py
  tiering.py
  pipeline.py
```

## Setup
1. Create env and install dependencies:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Create `.env` from `.env.example`:
```bash
copy .env.example .env
```

Set `LLM_PROVIDER` in `.env`:
- `LLM_PROVIDER=huggingface` or `LLM_PROVIDER=openai`

If `LLM_PROVIDER=huggingface`, set:
- `HF_ENDPOINT_URL`
- `HF_API_TOKEN`

Set `labeling.api_mode` in `configs/pipeline.yaml`:
- `tgi` for standard HF text-generation endpoint (`/` with `inputs` payload)
- `openai_compatible` for endpoints expecting `/v1/chat/completions`
- If you use `openai_compatible`, also set `labeling.model` (HF model id).

If `LLM_PROVIDER=openai`, set:
- `OPENAI_API_KEY`
- `OPENAI_MODEL` (example: `gpt-4o-mini`)
- `OPENAI_BASE_URL` (optional; default `https://api.openai.com`)

## Input Data
Download the TripAdvisor Hotel Reviews dataset CSV and place it anywhere locally.

Expected columns include:
- review text: `Review` (or `review` / `text`)
- rating: `Rating` (or `rating`)

## Run End-to-End
```bash
python scripts/run_pipeline.py --input-csv "C:\path\to\tripadvisor_hotel_reviews.csv"
```

## Test One Sentence
```bash
python scripts/test_sentence.py --sentence "The staff were helpful, the room was clean, and Wi-Fi was slow."
```

This prints one JSON object with:
- LLM labels for all configured attributes
- local model predictions from `artifacts/`

## Outputs
Generated in `data/processed/`:
- `reviews_prepared.csv`
- `sentences.csv`
- `llm_sentence_labels.csv`
- `sentence_predictions.csv`
- `model_metrics.csv`
- `hotel_attribute_tiers.csv`
- `attribute_evidence.csv`

Trained models in `artifacts/`:
- `*_sentiment_model.joblib`

## Notes
- The Kaggle dataset does not include explicit `hotel_id`, so this baseline creates pseudo-hotel buckets (`reviews_per_hotel_bucket` in config). Replace with real hotel IDs if available.
- LLM labels are used as weak supervision; classifiers are trained to scale inference across all sentences.
- Labeling uses one LLM call per sentence that returns all configured attributes together.
- Tier thresholds and low-evidence handling are configurable in `configs/pipeline.yaml`.
- Labeling is fail-fast by default (`labeling.fail_on_error: true`): pipeline stops on first endpoint/parsing error instead of writing partial `label_error:*` rows.
