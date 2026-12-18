# Project 04: Network Operations Alert Triage

## 1. Project Overview

**Objective:** Classify network operations alert windows into appropriate review queues using a neural classification model and similarity-based evidence retrieval.

The system supports three operational queue classes:

- `Routine`
- `Demand Spike`
- `Repeated Failure`

Incomplete or invalid inputs are routed to `Needs Review` rather than receiving an automatic decision.

## 2. Project Architecture

The project follows this workflow:

1. Ingest and validate simulated network events.
2. Generate event windows from individual simulation runs.
3. Split the dataset by complete runs into training, development and sealed-test cohorts.
4. Train and evaluate classification models.
5. Combine neural predictions with top-k similarity scores.
6. Run inference and return the review queue, confidence and supporting alert IDs.
7. Route incomplete inputs to `Needs Review`.

### Inference configuration

| Parameter | Value |
|---|---:|
| Neural architecture | 3–8–3 |
| Similarity neighbours (K) | 5 |
| Neural weight | 0.80 |
| Similarity weight | 0.20 |

The inference model uses three features:

- `request_rate`
- `failure_fraction`
- `request_rate_change`

## 3. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Windows PowerShell or a compatible terminal

### Create a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

Install the declared project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file includes:

- Streamlit – dashboard interface
- Sentence Transformers – semantic runbook search
- Joblib – saved retrieval index loading
- NumPy – neural model and embeddings
- Pandas – dataset processing
- Scikit-learn – classification and similarity
- Pytest – automated testing

## 4. Running the Streamlit Application

Launch the dashboard from the repository root:

```powershell
py -3.12 -m streamlit run app.py

## 5. Running the Inference Pipeline

From the repository root, execute:

```powershell
python src/d13_inference_pipeline.py
```

The pipeline reads:

- `Data/d13_examples.jsonl`
- `Output/d8_windows.csv`
- `Output/d9_split_ids.csv`
- `Output/d11_model/queue_neural_model.npz`
- `Output/d11_model/queue_neural_settings.json`

It writes inference results to:

`Output/d13_inference_results.jsonl`

Each result contains the evidence ID, inference status, review queue, confidence, supporting alert IDs and missing-input information.

## 6. Sample Input and Expected Output

### Example A: Complete input

**Input:**

```json
{
  "case_id": "valid_run007_w002",
  "evidence_id": "RUN007:W002",
  "run_id": "RUN007",
  "window_id": "W002",
  "window_start": "2026-12-07T10:05:00",
  "window_end": "2026-12-07T10:10:00",
  "requests": 102,
  "failures": 2,
  "duration_s": 300,
  "request_rate": 0.34,
  "failure_fraction": 0.019608,
  "request_rate_change": 0.023333,
  "failure_fraction_change": -0.001445
}
```

**Observed output:**

```json
{
  "evidence_id": "RUN007:W002",
  "status": "success",
  "review_queue": "Routine",
  "confidence": 0.9981894699818885,
  "supporting_alert_ids": [
    "RUN001:W002",
    "RUN006:W002",
    "RUN016:W002",
    "RUN012:W002",
    "RUN002:W004"
  ],
  "missing_fields": [],
  "missing_request_rate_change": false,
  "diagnostic_prediction": null,
  "diagnostic_confidence": null,
  "automatic_decision": true
}
```

### Example B: Missing required input

**Input:** The `requests` field is missing.

**Observed output:**

```json
{
  "evidence_id": "RUN007:W002",
  "status": "missing_required_input",
  "review_queue": "Needs Review",
  "confidence": null,
  "supporting_alert_ids": [],
  "missing_fields": ["requests"],
  "review_reason": "Required input feature is missing or invalid.",
  "diagnostic_prediction": "Routine",
  "diagnostic_confidence": 0.9977368374773606,
  "automatic_decision": false
}
```

### Example C: Missing request rate

**Input:** The `request_rate` field is missing.

**Observed output:**

```json
{
  "evidence_id": "RUN017:W004",
  "status": "missing_required_input",
  "review_queue": "Needs Review",
  "confidence": null,
  "supporting_alert_ids": [],
  "missing_fields": ["request_rate"],
  "review_reason": "Required input feature is missing or invalid.",
  "diagnostic_prediction": "Routine",
  "diagnostic_confidence": 0.9994167756689512,
  "automatic_decision": false
}
```

**Important:** Diagnostic predictions for incomplete inputs are retained for audit purposes only. They must not be treated as automatic decisions. The official queue remains `Needs Review`, and `automatic_decision` is `false`.

These examples are observed outputs from the supplied inference run; they are not guaranteed outputs for arbitrary future inputs.

## 7. Final Evaluation Results

The final evaluation used the sealed-test cohort.

| Metric | Result |
|---|---:|
| Total sealed records | 24 |
| Eligible automatic predictions | 18 |
| Needs Review | 6 |
| Correct predictions | 18 |
| Errors | 0 |
| Macro-F1 | 1.0000 |
| Accuracy | 1.0000 |
| Automatic prediction coverage | 75% |
| Needs Review rate | 25% |

**Scoring clarification:** Macro-F1 and accuracy were calculated over the 18 eligible automatic predictions, not all 24 sealed records. The six incomplete records were excluded from classification scoring and routed to `Needs Review`.

### Sealed cohort class distribution

| Queue class | Total records | Eligible records |
|---|---:|---:|
| Demand Spike | 2 | 2 |
| Repeated Failure | 8 | 6 |
| Routine | 14 | 10 |

## 8. Limitations

- The dataset is based on synthetic offline simulations, not live network telemetry.
- The sealed evaluation contains only 24 records.
- Demand Spike has only two eligible sealed-test examples.
- The missing `request_rate` experiment simulates a missing derived feature; it does not represent an actual raw sensor outage.
- Diagnostic predictions for incomplete inputs are audit-only and must not trigger automatic actions.
- The reported evaluation scores should not be generalized to real-world network traffic without further testing.

## 9. Development History

### Day 6 – Project Scope
- Defined project objectives, queue classification rules and acceptance criteria.
- Prepared source inventory and initial project documentation.

### Day 7 – Data Ingestion
- Implemented event ingestion and validation.
- Added reconciliation checks and handling for invalid records.

### Day 8 – Event Window Generation
- Generated 120 event windows from 30 simulated runs.
- Created 24 runbook cards and three queue labels.

### Day 9 – Dataset Splitting
- Created run-isolated training (72), development (24) and sealed-test (24) splits.
- Built TF-IDF and MiniLM retrieval indexes.
- Verified split isolation.

### Day 10 – Baseline Model
- Implemented majority-class and linear classification baselines.
- Selected the linear model with development Macro-F1 of **1.0000**.

### Day 11 – Neural Model
- Implemented a NumPy neural network (3–8–3 architecture).
- Achieved development Macro-F1 of **1.0000**.
- Saved the trained model and configuration.

### Day 12 – Similarity Integration
- Integrated top-5 similarity-based retrieval.
- Combined neural predictions (80%) and similarity scores (20%).
- No development accuracy improvement over the neural-only model.

### Day 13 – Inference Pipeline
- Integrated the saved neural model and similarity retrieval.
- Added confidence scores, supporting alert IDs and review handling.

### Day 14 – Validation and Regression
- Strengthened required-feature validation.
- Added missing-input handling and regression tests.
- All 3 regression cases passed.

### Day 15 – Clean Replay
- Verified inference using saved model artifacts.
- Replayed 3 test cases successfully, including missing-input handling.
- Generated output audit and Week 3 manifest.

### Day 16 – Benchmark and Diagnosis
- Locked and verified the 24-record development cohort.
- Compared Day 10 and Day 11 models using Macro-F1.
- Both achieved **1.0000 Macro-F1**, with zero disagreements.
- Completed group metrics and documented evaluation limitations.
- Identified limited Demand Spike representation (2 records) for further stress testing.

### Day 17 – Model Stress Testing
- Selected missing `request_rate` as the stress-test scenario.
- Created 24 paired examples using the frozen Day 11 neural model.
- Compared predictions and confidence scores before and after removing the feature.
- Identified 2 incorrect prediction changes (Demand Spike → Routine).
- Routed all 24 missing-input cases to `Needs Review`.
- Documented findings, limitations and a proposed input-validation correction.

### Day 18 – Final Evaluation
- Selected Candidate B: audit-only diagnostic prediction.
- Preserved complete-input predictions and frozen model settings.
- Evaluated 24 sealed records: 18 automatic predictions and 6 routed to `Needs Review`.
- Achieved **1.0000 Macro-F1 and accuracy** across 18 eligible records, with zero errors.
- Completed final metrics, report, run log and workbook.
- Documented evaluation limitations.

### Day 19 – Release Preparation
- Inventoried project code, dependencies, model assets, data references, licenses and execution commands.
- Updated the README and prepared the model card with setup instructions, sample inputs, expected outputs, evaluation metrics and limitations.
- Created a clean Python 3.12 virtual environment and installed the declared dependencies.
- Loaded the saved model and successfully executed the Day 13 inference pipeline.
- Compared the three generated JSON records with the refreshed expected-output reference; all three matched.
- Prepared the release candidate documentation and clean-run rehearsal log.
- Created a Day 20 demonstration script covering complete input, missing-input handling and evaluation metrics.

### Day 20 – Final Demonstration and Release

- Checked the final project against the Day 6 acceptance criteria.
- Demonstrated normal and missing-input cases with actual inference outputs.
- Verified that incomplete inputs are safely routed to `Needs Review`.
- Replayed the project in a fresh Python 3.12 environment.
- Ran the packaged test suite; all 23 tests passed.
- Prepared the final release ZIP with source code, model, results, README and limitations.
- Completed all four task-wise commits (D20T1–D20T4) and created the `D20-release` tag.
- Documented pending operational approval and formal submission.

### Personal Repository Verification – December 2026

- Copied the application source code and required runtime artifacts into a separate repository.
- Configured Python 3.12 dependencies and Git ignore rules.
- Successfully launched the Streamlit application.
- Verified all four application sections.
- Ran the automated test suite: **26 tests passed**.