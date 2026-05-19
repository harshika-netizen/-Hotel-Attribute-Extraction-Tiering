# ML Engineer Take-Home: Hotel Curator

## 1. Problem Framing
This project extracts structured hotel-quality signals from unstructured review text and maps those signals to hotel-level tiers (`Elite`, `Superior`, `Premium`, `Fail`) with sentence evidence.

## 2. Attribute Scope
Selected attributes:
1. `room_size` (numeric/factual)
2. `wifi_quality` (sentiment)
3. `cleanliness` (sentiment)
4. `location_accessibility` (factual/sentiment proxy)
5. `staff_service` (sentiment)

Rationale: this mix satisfies numeric + sentiment requirements and aligns with common traveler decision criteria.

## 3. Data Exploration & Constraints
- Base dataset: TripAdvisor Hotel Reviews (Kaggle).
- Limitation: no explicit `hotel_id` in this dataset variant.
- Practical workaround: pseudo-hotel grouping via review buckets (configurable).
- Risks: pseudo-grouping can distort true hotel-level aggregation; treated as a prototype constraint.

## 4. Labeling Strategy (LLM Weak Supervision)
- Unit of labeling: sentence-level (supports evidence tracing).
- Label source: Hugging Face Inference Endpoint LLM.
- JSON schema per sentence x attribute:
  - `mentioned`, `sentiment`, `value`, `confidence`, `rationale`
- Why: balances quality and speed for a take-home scope.

## 5. Modeling
- Sentiment attributes: TF-IDF + Logistic Regression per attribute.
- Numeric attribute (`room_size`): regex extraction with unit normalization to sqft.
- Weak-label to model distillation: train on LLM-labeled subset, infer over full sentence corpus.

## 6. Tier Aggregation
- Aggregate by `hotel_id x attribute`.
- Sentiment score mapping:
  - positive = 1.0, neutral = 0.5, negative = 0.0
- Tier thresholds configurable in `configs/pipeline.yaml`.
- Low evidence: enforce `Fail` when evidence count below threshold.
- Contradiction handling: downgrade if positive/negative conflict ratio is high.

## 7. Evaluation Methodology
- Per-attribute classification metrics on held-out split:
  - Accuracy, Macro-F1, Weighted-F1.
- Error analysis checklist:
  - sarcasm/negation
  - attribute overlap in one sentence
  - false mentions from keyword fallback
  - LLM JSON-format failures

## 8. Limitations & Risks
1. Pseudo-hotel IDs limit true business validity of hotel tiers.
2. LLM weak labels may encode model biases.
3. Rule-based mention detection can miss implicit references.
4. Numeric room-size extraction only works when explicit units are present.


