# NetTriage – Network Operations Alert Triage

## 1. Project Overview

NetTriage is an AI-powered network operations alert triage system designed to classify network activity into operational review queues using machine learning and similarity-based evidence retrieval.

The system analyses network alert features and classifies them into three categories:

- **Routine** – Normal network activity.
- **Demand Spike** – Unusual increase in request activity.
- **Repeated Failure** – Repeated service or request failures.

Incomplete or invalid inputs are routed to **Needs Review** instead of receiving an automatic classification.

## 2. Key Features

### Alert Triage
- Accepts network activity details from users.
- Calculates derived features such as request rate and failure fraction.
- Combines neural network and similarity-based predictions.
- Provides the predicted queue, model score, and supporting alert IDs.
- Routes incomplete inputs to Needs Review.

### Runbook Assistant
- Retrieves relevant troubleshooting procedures from a knowledge base of 24 runbook cards.
- Uses hybrid retrieval combining lexical and semantic search.
- Applies a relevance threshold to avoid returning weak matches.

### Alert History
- Stores previously processed alerts using SQLite.
- Allows users to review historical alert information and predictions.

### Model Health
- Displays model parameters and evaluation information.
- Provides visibility into the loaded model configuration and performance metrics.

### AI Copilot
- Provides a conversational interface for network-related questions.
- Uses Qwen 2.5 1.5B Instruct through locally hosted Ollama.
- Operates independently of the main machine learning prediction pipeline.

## 3. Technical Architecture

The project follows this workflow:

1. Ingest and validate simulated network events.
2. Generate event windows from individual simulation runs.
3. Split the dataset into training, development, and sealed-test cohorts by complete runs.
4. Train and evaluate classification models.
5. Combine neural predictions with similarity-based scores.
6. Process new alert inputs through the inference pipeline.
7. Return the predicted review queue and supporting evidence.
8. Route incomplete or invalid inputs to Needs Review.

### Machine Learning Configuration

| Parameter | Value |
|---|---|
| Neural network architecture | 3–8–3 |
| Input features | 3 |
| Hidden neurons | 8 |
| Output classes | 3 |
| Similarity neighbours (K) | 5 |
| Neural network weight | 80% |
| Similarity weight | 20% |

**Input features:**
- `request_rate`
- `failure_fraction`
- `request_rate_change`

The final prediction scores are calculated using:

`Combined Scores = (0.80 × Neural Scores) + (0.20 × Similarity Scores)`

The class with the highest combined score determines the predicted queue for eligible inputs.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core development |
| Streamlit | Web application interface |
| NumPy | Neural network computations |
| Pandas | Dataset processing |
| Scikit-learn | Classification and similarity operations |
| Sentence Transformers | Semantic runbook retrieval |
| SQLite | Alert history storage |
| Ollama | Local AI model execution |
| Qwen 2.5 1.5B Instruct | AI Copilot |
| Pytest | Automated testing |
| Git & GitHub | Version control |

## 5. Project Structure

```text
NetTriage/
│
├── app.py
├── app/
│   ├── database.py
│   └── services/
│       ├── triage.py
│       ├── runbooks.py
│       └── ai_copilot.py
│
├── pages/
│   ├── 1_Alert_Triage.py
│   ├── 2_Runbook_Assistant.py
│   ├── 3_Alert_History.py
│   ├── 4_Model_Health.py
│   └── 5_AI_Copilot.py
│
├── src/
│   └── d13_inference_pipeline.py
│
├── Data/
├── Output/
├── tests/
├── requirements.txt
└── README.md
```

## 6. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Ollama
- Qwen 2.5 1.5B Instruct model
- Windows PowerShell or a compatible terminal

### Clone the repository

```powershell
git clone <repository-url>
cd <repository-folder>
```

### Create a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Set up Ollama for AI Copilot

Install Ollama, then download the required model:

```powershell
ollama pull qwen2.5:1.5b-instruct
```

Start the Ollama service before using the AI Copilot feature.

The Ollama model is required only for AI Copilot; the main Alert Triage prediction pipeline does not depend on it.

## 7. Running the Application

Start the Streamlit application from the repository root:

```powershell
py -3.12 -m streamlit run app.py
```

The application opens in the browser and provides access to all five functional pages.

### Running the Inference Pipeline

```powershell
py -3.12 src/d13_inference_pipeline.py
```

The pipeline uses the saved model artifacts and project data to generate inference results.

## 8. Model Evaluation

The final evaluation was performed on a sealed-test cohort of 24 records.

| Metric | Result |
|---|---:|
| Total sealed records | 24 |
| Eligible automatic predictions | 18 |
| Correct predictions | 18 |
| Classification errors | 0 |
| Macro-F1 | 1.0000 |
| Accuracy | 1.0000 |
| Automatic prediction coverage | 75% |
| Needs Review rate | 25% |

**Evaluation clarification:** Accuracy and Macro-F1 were calculated over the 18 eligible automatic predictions. The remaining six incomplete records were routed to Needs Review and excluded from classification scoring.

These results represent a small synthetic evaluation dataset and should not be interpreted as guaranteed real-world performance.

## 9. Testing

The project includes automated tests to validate input handling, inference behaviour, and application functionality.

Run the test suite using:

```powershell
py -3.12 -m pytest .\tests -q --import-mode=importlib
```

**Latest verified result:** 26 tests passed.
---

**NetTriage – Combining machine learning, evidence-based retrieval, and conversational AI to support network operations alert triage.**
