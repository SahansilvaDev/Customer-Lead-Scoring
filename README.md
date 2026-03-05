# Customer Lead Scoring — AI System

An end-to-end machine learning system that predicts whether a sales lead will convert, built as part of the Associate AI Engineer Technical Examination.

---

## Problem Statement

**Option 1: Customer Lead Scoring** — Build a model that predicts whether a lead will convert based on features such as industry, budget, country, inquiry type, previous interaction count, and more.

This is a **binary classification** problem relevant to CRM platforms where sales teams need to prioritize high-potential leads.

---

## Project Structure

```
├── data/
│   ├── raw/               # Raw synthetic dataset (leads.csv)
│   └── processed/         # Train/test splits after preprocessing
├── models/
│   ├── best_model.joblib  # Trained best model
│   ├── scaler.joblib      # StandardScaler artifact
│   ├── encoders.joblib    # LabelEncoder artifacts
│   ├── feature_columns.json
│   ├── model_metadata.json
│   ├── model_comparison.csv
│   └── plots/             # Confusion matrices, ROC curves, feature importance
├── notebooks/
│   └── eda.ipynb          # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py  # Synthetic data generation
│   ├── data_processing.py   # Data cleaning, feature engineering, encoding
│   ├── train_model.py       # Model training & evaluation
│   └── api.py               # FastAPI serving endpoint
├── .env                   # Environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dataset

**Synthetic dataset** with **5,500 records** generated via `src/generate_dataset.py`.

| Feature | Type | Description |
|---|---|---|
| `industry` | Categorical | Technology, Healthcare, Finance, etc. (8 values) |
| `country` | Categorical | USA, UK, India, Germany, etc. (8 values) |
| `inquiry_type` | Categorical | Product Demo, Pricing, Partnership, etc. (5 values) |
| `lead_source` | Categorical | Website, Referral, Social Media, etc. (5 values) |
| `company_size` | Categorical | 1-10, 11-50, 51-200, 201-500, 500+ |
| `budget` | Numerical | Lead's stated budget (log-normal, right-skewed) |
| `previous_interaction_count` | Numerical | Count of prior interactions (Poisson) |
| `lead_age_days` | Numerical | Days since lead was created |
| `website_visits` | Numerical | Number of website visits |
| `email_open_rate` | Numerical | Proportion of emails opened (0–1) |
| `converted` | **Target** | 1 = converted, 0 = not converted (~30% rate) |

**Realistic characteristics:**
- ~5% missing values in `budget`, `industry`, `email_open_rate`, `previous_interaction_count`, `company_size`
- Class imbalance: ~30% positive (converted)
- Realistic distributions (log-normal budget, Poisson counts, beta rates)

---

## Data Preprocessing

Implemented in `src/data_processing.py`:

| Step | Method | Rationale |
|---|---|---|
| **Missing values** | Median (numerical), Mode (categorical) | Median is robust to outliers in right-skewed budget |
| **Feature Engineering** | `log_budget` = log(1+budget) | Reduces right-skew for better model performance |
| | `interaction_rate` = interactions / (lead_age + 1) | Captures engagement intensity, not just count |
| | `engagement_score` = visits × email_open_rate | Composite engagement signal |
| | `budget_per_visit` = budget / (visits + 1) | Lead quality proxy |
| **Encoding** | LabelEncoder for all categoricals | Simple encoding suitable for tree-based models |
| **Scaling** | StandardScaler on numerical + engineered features | Required for Logistic Regression; harmless for trees |
| **Split** | 80/20 stratified train/test split | Preserves class distribution |

---

## Model Development

Implemented in `src/train_model.py`. Three models trained and compared:

| Model | Why Selected |
|---|---|
| **Logistic Regression** | Baseline — interpretable, fast, good reference point |
| **Random Forest** | Ensemble of decision trees — handles non-linear relationships, robust |
| **Gradient Boosting** | Sequential boosting — typically highest accuracy for tabular data |

### Evaluation Metrics

All models evaluated on:
- **Accuracy** — overall correctness
- **Precision** — of predicted conversions, how many actually converted
- **Recall** — of actual conversions, how many were identified
- **F1-Score** — harmonic mean of precision and recall (key metric for imbalanced data)
- **ROC-AUC** — discrimination ability across all thresholds
- **Confusion Matrix** — visual breakdown of TP/TN/FP/FN

### Final Model Selection

The model with the **highest F1-Score** is automatically selected and saved. F1 is chosen as the primary metric because:
1. The dataset is imbalanced (~30% conversion)
2. Both false positives (wasting sales effort) and false negatives (missing real leads) are costly
3. F1 balances precision and recall

---

## API — Deployment Simulation

Implemented in `src/api.py` using **FastAPI**.

### Start the server

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service info & health |
| GET | `/health` | Health check |
| POST | `/predict` | Predict lead conversion |
| GET | `/model-info` | Model metadata & metrics |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "industry": "Technology",
    "country": "USA",
    "inquiry_type": "Product Demo",
    "lead_source": "Referral",
    "company_size": "51-200",
    "budget": 25000,
    "previous_interaction_count": 5,
    "lead_age_days": 30,
    "website_visits": 8,
    "email_open_rate": 0.35
  }'
```

### Example Response

```json
{
  "prediction": "Converted",
  "conversion_probability": 0.7823,
  "confidence": 0.7823,
  "model_used": "Gradient Boosting"
}
```

### Interactive API Docs

Visit `http://localhost:8000/docs` for Swagger UI where you can test the endpoint interactively.

---

## How to Run

### 1. Install dependencies

```bash
uv add -r requirements.txt
```

### 2. Generate dataset

```bash
uv run -m src.generate_dataset
```

### 3. Preprocess data

```bash
uv run -m src.data_processing
```

### 4. Train models

```bash
uv run -m src.train_model
```

### 5. Start API

```bash
uvicorn src.api:app --reload
```

---

## Optimization & Scaling Explanation

### Scaling to 100k+ Records

- **Data pipeline**: Switch from in-memory pandas to chunked processing or Dask/PySpark for datasets that don't fit in memory.
- **Model training**: Use incremental learning (`partial_fit`) or distributed training (Spark MLlib, Ray).
- **Feature store**: Centralize features in a feature store (e.g., Feast) to avoid recomputation.
- **Database**: Store leads in PostgreSQL; use SQL-based feature extraction for efficiency.

### Retraining Strategy

- **Scheduled retraining**: Weekly/monthly batch retraining with new lead data.
- **Trigger-based**: Retrain when model performance drifts below a threshold (e.g., F1 < 0.70).
- **Pipeline**: Use an orchestrator (Airflow, Prefect) to automate: data pull → preprocess → train → evaluate → deploy.
- **A/B testing**: Deploy new model alongside old; compare live performance before full rollover.

### Monitoring

- **Model drift**: Track prediction distribution over time; alert if conversion rate predictions diverge from actuals.
- **Data drift**: Monitor incoming feature distributions vs. training distribution (e.g., using Evidently AI).
- **API health**: Track latency (p50/p95/p99), error rates, throughput via Prometheus + Grafana.
- **Logging**: Log every prediction with input features and output for audit and debugging.

### Cost Considerations for Cloud Deployment

| Component | Option | Est. Monthly Cost |
|---|---|---|
| **Compute** | Railway / Render free tier, or a small VM | $0 – $10 |
| **Model storage** | Git LFS, or cloud object storage (e.g., GCS, Azure Blob) | < $1 |
| **API hosting** | Docker on Railway / Render / Fly.io | $0 – $7 (free tiers available) |
| **Monitoring** | Grafana Cloud free tier | $0 |
| **CI/CD** | GitHub Actions (free for public repos) | $0 |

**Total estimated cost: $0–$18/month** using free tiers and lightweight infrastructure.

---

## Technologies Used

- **Python 3.10+**
- **pandas, NumPy** — data processing
- **scikit-learn** — model training & evaluation
- **matplotlib, seaborn** — visualization
- **FastAPI** — REST API
- **joblib** — model serialization
- **python-dotenv** — environment management

---

## Author

SahansilvaDev(sahanspeask.com)