# Project 04: Network Operations Alert Triage

## Day 6 – Project Scope
- Defined project objectives, queue classification rules and acceptance criteria.
- Prepared source inventory and initial project documentation.

## Day 7 – Data Ingestion
- Implemented event ingestion and validation.
- Added reconciliation checks and handling for invalid records.

## Day 8 – Event Window Generation
- Generated 120 event windows from 30 simulated runs.
- Created 24 runbook cards and three queue labels.

## Day 9 – Dataset Splitting
- Created run-isolated training (72), development (24) and sealed-test (24) splits.
- Built TF-IDF and MiniLM retrieval indexes.
- Verified split isolation.

## Day 10 – Baseline Model
- Implemented majority-class and linear classification baselines.
- Selected the linear model with development Macro-F1 of **1.0000**.

## Day 11 – Neural Model
- Implemented a NumPy neural network (3–8–3 architecture).
- Achieved development Macro-F1 of **1.0000**.
- Saved the trained model and configuration.

## Day 12 – Similarity Integration
- Integrated top-5 similarity-based retrieval.
- Combined neural predictions (80%) and similarity scores (20%).
- No development accuracy improvement over the neural-only model.

## Day 13 – Inference Pipeline
- Integrated the saved neural model and similarity retrieval.
- Added confidence scores, supporting alert IDs and review handling.

## Day 14 – Validation and Regression
- Strengthened required-feature validation.
- Added missing-input handling and regression tests.
- All 3 regression cases passed.

## Day 15 – Clean Replay
- Verified inference using saved model artifacts.
- Replayed 3 test cases successfully, including missing-input handling.
- Generated output audit and Week 3 manifest.

## Day 16 – Benchmark and Diagnosis
- Locked and verified the 24-record development cohort.
- Compared Day 10 and Day 11 models using Macro-F1.
- Both achieved **1.0000 Macro-F1**, with zero disagreements.
- Completed group metrics and documented evaluation limitations.
- Identified limited Demand Spike representation (2 records) for further stress testing.

## **Day 17 – Model Stress Testing**

- Selected missing `request_rate` as the stress-test scenario.
- Created 24 paired examples using the frozen Day 11 neural model.
- Compared predictions and confidence scores before and after removing the feature.
- Identified 2 incorrect prediction changes (Demand Spike → Routine).
- Routed all 24 missing-input cases to `Needs Review`.
- Documented findings, limitations and a proposed input-validation correction.

## **Day 18 – Final Evaluation**

- Selected Candidate B: audit-only diagnostic prediction.
- Preserved complete-input predictions and frozen model settings.
- Evaluated 24 sealed records: 18 automatic predictions and 6 routed to `Needs Review`.
- Achieved **1.0000 Macro-F1 and accuracy** across 18 eligible records, with zero errors.
- Completed final metrics, report, run log and workbook.
- Documented evaluation limitations.
