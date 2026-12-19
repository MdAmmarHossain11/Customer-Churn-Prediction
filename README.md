# Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue.svg?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-EC6B23)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-12%20passed-success)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end machine-learning application that estimates the likelihood that a telecom customer will churn. The project combines exploratory data analysis, reproducible preprocessing, model comparison, class-imbalance experiments, hyperparameter tuning, a FastAPI prediction service, and a Streamlit user interface.

> **Model disclaimer:** Predictions are decision-support estimates, not guaranteed customer outcomes. They should be interpreted alongside customer context and business judgment.

## Business problem

Customer churn directly affects recurring revenue and retention costs. This project frames churn as a binary classification problem: identify customers who are likely to leave so that a retention team can prioritize proactive outreach, service improvements, or appropriate offers.

The model uses demographic, account, service, contract, and billing information to estimate the probability of churn for an individual customer or a batch of customers.

## Highlights

- **Selected model:** tuned XGBoost classifier
- **Decision threshold:** 0.62, selected on validation data to maximize F1-score
- **Final test F1-score:** 63.35%
- **Final test recall:** 69.79% of churners identified
- **API:** single, JSON batch, and CSV batch prediction endpoints
- **Frontend:** validated Streamlit form backed by the FastAPI service
- **Automated API tests:** 12 passed

## System architecture

```mermaid
flowchart LR
    A[IBM Telco Customer Churn data] --> B[EDA and preprocessing notebooks]
    B --> C[Preprocessor artifact]
    B --> D[Tuned XGBoost model package]
    E[Streamlit frontend] -->|POST /predict| F[FastAPI service]
    F --> G[Pydantic input validation]
    G --> C
    C --> D
    D --> H[Probability, risk level, and prediction]
    H --> E
```

### Prediction workflow

1. A user enters all 19 customer fields in Streamlit, or a client submits JSON/CSV to FastAPI.
2. The UI and API validate field values and dependent service choices.
3. FastAPI loads the saved `ColumnTransformer` preprocessor and XGBoost model package.
4. Inputs are transformed into the same 45-feature representation used during training.
5. The model returns churn probability; a probability of at least **0.62** is classified as churn.
6. The response includes the binary prediction, probability, descriptive risk band, and decision threshold.

## Dataset

The project uses the [IBM Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

| Item | Verified value |
| --- | ---: |
| Customers | 7,043 |
| Raw columns | 21 |
| Modeling features | 19 |
| Churned customers | 1,869 (26.54%) |
| Retained customers | 5,174 (73.46%) |
| Train/test split | 5,634 / 1,409 |
| Split strategy | Stratified, 80/20, `random_state=42` |

The raw dataset is intentionally ignored by Git. To reproduce the notebook workflow, download the CSV and save it as:

```text
data/raw/telco_customer_churn.csv
```

## Exploratory data analysis

The analysis identifies meaningful retention signals. These relationships are descriptive, not causal.

| Finding | Business interpretation |
| --- | --- |
| Month-to-month customers have a 42.71% churn rate. | Customers without a long-term commitment are a key retention segment. |
| Two-year contracts have a 2.83% churn rate. | Longer commitments are strongly associated with retention. |
| Mean tenure is 17.98 months for churned customers versus 37.57 months for retained customers. | Early-tenure customers may benefit from onboarding and engagement interventions. |
| Mean monthly charge is $74.44 for churned customers versus $61.27 for retained customers. | Pricing, perceived value, or service quality should be reviewed for higher-charge segments. |
| Fiber-optic customers have a 41.89% churn rate. | This service segment merits targeted investigation. |
| Electronic-check users have a 45.29% churn rate. | Payment experience may be a useful retention touchpoint. |
| Customers without online security or tech support have churn rates of 41.77% and 41.64%. | Support and security add-ons may be associated with retention opportunities. |

The exploratory workflow also found 11 whitespace-only `TotalCharges` values, no duplicate rows, and no IQR-detected outliers in tenure, monthly charges, or total charges.

| Churn distribution | Tenure by churn | Monthly charges by churn |
| --- | --- | --- |
| ![Churn distribution](reports/figures/01_churn_distribution.png) | ![Tenure by churn](reports/figures/04_tenure_by_churn.png) | ![Monthly charges by churn](reports/figures/05_monthly_charges_by_churn.png) |

## Preprocessing pipeline

The preprocessing workflow is fit on the training data only and reused for inference.

1. Converts `TotalCharges` to numeric; its 11 whitespace-only values become missing.
2. Removes `customerID`, which is an identifier rather than a predictive customer attribute.
3. Splits data using a stratified 80/20 train/test split.
4. Applies median imputation and `StandardScaler` to four numeric features: `SeniorCitizen`, `tenure`, `MonthlyCharges`, and `TotalCharges`.
5. Applies most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")` to 15 categorical features.
6. Combines transformations with a scikit-learn `ColumnTransformer`.

The fitted pipeline produces **45 transformed features** and is saved as `models/preprocessor.joblib`.

## Model development and selection

Initial models were trained and compared on the held-out test split.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.19% | 63.34% |
| XGBoost | 80.70% | 67.35% | 52.94% | 59.28% | 84.44% | 66.24% |
| Random Forest | 77.57% | 60.00% | 46.52% | 52.41% | 81.86% | 60.75% |
| Decision Tree | 72.89% | 48.96% | 50.53% | 49.74% | 65.73% | 37.87% |

Although Logistic Regression had the strongest default-threshold F1-score, XGBoost had the strongest ranking metrics. It was retained for further optimization and ultimately selected after threshold optimization.

### Class imbalance handling

The training set contains 4,139 non-churn and 1,495 churn records, an imbalance ratio of approximately 2.77:1. The project evaluated:

- Class-weighted Logistic Regression
- Class-weighted Random Forest
- XGBoost with `scale_pos_weight`
- SMOTE with Logistic Regression and Random Forest

The best initial validation F1-score came from class-weighted Logistic Regression (0.6331). SMOTE was competitive, but class weighting avoided creating synthetic examples. These experiments informed model selection rather than replacing the final threshold-optimized comparison.

### Hyperparameter tuning and threshold optimization

`RandomizedSearchCV` with stratified 3-fold cross-validation and F1 scoring was used for Logistic Regression, Random Forest, and XGBoost.

The selected XGBoost configuration is:

```text
n_estimators=400
max_depth=2
learning_rate=0.05
subsample=0.9
colsample_bytree=0.8
scale_pos_weight=2.7684
random_state=42
```

Thresholds from 0.10 to 0.90 were evaluated on validation probabilities. XGBoost produced the best validation F1-score at **0.62**:

| Model | Best threshold | Validation precision | Validation recall | Validation F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression – tuned | 0.64 | 61.59% | 67.56% | 64.43% |
| **XGBoost – tuned** | **0.62** | **61.88%** | **70.57%** | **65.94%** |
| Random Forest – tuned | 0.57 | 59.15% | 70.23% | 64.22% |

The selected XGBoost model was then refit on the full original training set and evaluated on the untouched test set.

## Final model performance

| Metric | Test result |
| --- | ---: |
| Model | Tuned XGBoost |
| Classification threshold | 0.62 |
| Accuracy | 78.57% |
| Precision | 58.00% |
| Recall | 69.79% |
| F1-score | 63.35% |
| ROC-AUC | 84.50% |
| PR-AUC | 66.39% |

The 0.62 threshold maximized validation F1-score for the selected XGBoost model. It is stricter than the default 0.50 threshold and should be revisited if the relative business cost of missed churners and unnecessary retention actions changes.

Risk bands shown in the application are descriptive and separate from the classification threshold:

- **Low:** probability below 0.30
- **Medium:** probability from 0.30 to below 0.60
- **High:** probability of 0.60 or higher

## Streamlit frontend

The Streamlit application provides:

- A blank 19-field customer form grouped into customer, service, and contract/billing sections
- Required-field feedback before a prediction can be submitted
- Validation of phone-service and internet-service combinations
- A clear/reset form action
- Churn probability, risk band, threshold, and churn decision
- Suggested retention or customer-success actions based on the result
- User-friendly API connection, timeout, and HTTP-error messages

The frontend calls the FastAPI service rather than loading the model directly. It requires an API base URL in `.streamlit/secrets.toml`, which is ignored by Git:

```toml
# .streamlit/secrets.toml
API_BASE_URL = "http://127.0.0.1:8000"
```

## FastAPI service

The API validates input using Pydantic schemas before invoking the prediction module.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | API welcome message and documentation path |
| `GET` | `/health` | Health-check response |
| `POST` | `/predict` | Predict churn for one customer |
| `POST` | `/predict/batch` | Predict churn for 1–100 customer records |
| `POST` | `/predict/csv` | Upload a CSV for batch scoring; 5 MB and 5,000-row limits |

Interactive API documentation is available locally at `http://127.0.0.1:8000/docs` after the service starts.

### Single-prediction example

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0
  }'
```

The example request above produced the following response against the local model artifacts during documentation review:

```json
{
  "prediction": 1,
  "prediction_label": "Churn",
  "churn_probability": 0.8236703276634216,
  "risk_level": "High",
  "threshold": 0.6199999999999998
}
```

### Batch and CSV requests

For JSON batch scoring, send `{"customers": [<customer-1>, <customer-2>]}` to `/predict/batch`. The response contains `total_customers` and one prediction object per customer.

For CSV scoring, provide all 19 model input columns and upload the file to `/predict/csv`:

```bash
curl -X POST "http://127.0.0.1:8000/predict/csv" \
  -F "file=@customers.csv"
```

Extra CSV columns are ignored; missing required columns or invalid service combinations return validation errors.

## Installation and local execution

### 1. Clone and create a virtual environment

```powershell
git clone https://github.com/MdAmmarHossain11/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure the Streamlit-to-API connection

Create `.streamlit/secrets.toml` as shown in the Streamlit section, using a local API URL for local development. Do not commit this file.

### 3. Start the API

```bash
uvicorn api.main:app --reload
```

### 4. Start the Streamlit application

In a second terminal with the environment activated:

```bash
streamlit run app.py
```

### 5. Run tests

```bash
pytest -q
```

Latest verified result:

```text
12 passed, 1 warning
```

### Reproduce the training workflow

The inference artifacts `models/preprocessor.joblib` and `models/final_churn_model_package.joblib` are currently version-controlled and are used by the API. The raw dataset and processed dataset are ignored, so they must be prepared to rerun the notebooks.

Install the notebook-only dependencies that are imported by the workflow but are not presently listed in `requirements.txt`:

```bash
python -m pip install imbalanced-learn matplotlib seaborn scipy jupyter
```

Then run the notebooks in order:

```text
01_data_understanding.ipynb
02_eda.ipynb
03_preprocessing.ipynb
04_model_training.ipynb
05_model_evaluation.ipynb
06_model_optimization.ipynb
```

## Testing

`tests/test_api.py` contains 12 API tests covering:

- Root and health endpoints
- Single and JSON batch prediction
- Input-range and dependent-service validation
- Empty and oversized batch validation
- Valid CSV scoring
- Invalid CSV extension and missing-column handling

Current gaps include Streamlit UI tests, direct unit tests for `src/prediction.py`, and edge-case CSV coverage for file size, row count, malformed files, and invalid row values.

## Technologies

- Python
- Pandas and NumPy
- scikit-learn
- XGBoost
- imbalanced-learn / SMOTE
- FastAPI and Pydantic
- Streamlit
- Joblib
- Matplotlib and Seaborn
- Pytest
- Jupyter Notebook

## Project structure

```text
CustomerChurnPrediction/
├── app.py                         # Streamlit client
├── api/
│   ├── main.py                    # FastAPI routes
│   ├── schemas.py                 # Pydantic schemas
│   └── openapi.json               # Checked-in API schema; currently stale
├── data/
│   ├── raw/                       # Ignored source dataset location
│   └── processed/                 # Ignored processed-data location
├── models/
│   ├── preprocessor.joblib
│   └── final_churn_model_package.joblib
├── notebooks/                     # Six analysis, training, and optimization notebooks
├── reports/
│   ├── figures/                   # EDA charts
│   └── *.csv                      # Evaluation and tuning outputs
├── src/
│   ├── inspect_data.py
│   └── prediction.py
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md
```

## Deployment

The repository contains a Streamlit secret-based API configuration, but external deployment availability was not independently verified during this documentation review. For that reason, this README does not label an external URL as live. Confirmed production URLs can be added here after a deployment health check.

## Limitations and future improvements

- This is a retrospective supervised-learning model; it does not establish why a customer churns.
- Results depend on the dataset and may not generalize to another telecom provider without validation and retraining.
- The classification threshold should reflect current retention costs and campaign capacity.
- Add CI, deployment-as-code, model/data versioning, and monitoring before production use.
- Expand test coverage for UI behavior, artifact compatibility, and API edge cases.

## Author

**Md. Ammar Hossain**

- GitHub: [MdAmmarHossain11](https://github.com/MdAmmarHossain11)
- Repository: [Customer-Churn-Prediction](https://github.com/MdAmmarHossain11/Customer-Churn-Prediction)

## License

This project is licensed under the [MIT License](LICENSE).
