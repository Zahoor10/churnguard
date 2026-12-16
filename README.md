# ChurnGuard

Predicts whether a telecom customer is about to leave, and serves that prediction
over an HTTP API with a small web UI on top.

The point of the project is not the model. It is the whole path: a messy CSV in,
a model chosen on validation data, honest numbers on data it has never seen, and
a service another program can call.

![The demo UI](docs/screenshots/ui-desktop-high-risk.png)

## Results

Every number in the tables below is in `models/metrics.json`, and re-running
`python -m churn.train` reproduces that file exactly, apart from the training time
itself. The split is 4,212 customers to train, 1,404 to validate, 1,405 held out.

Chosen model: **gradient boosting**, because it had the best ROC AUC on the
validation split (0.858, against 0.851 for logistic regression and
0.857 for the random forest). Everything in the table below is measured once, on the
1,405 customers held out from training and never used for any decision.

| Model | ROC AUC | Accuracy | Precision | Recall | F1 | Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| logistic regression | 0.843 | 0.750 | 0.518 | 0.761 | 0.617 | 0.53 |
| random forest | 0.848 | 0.767 | 0.541 | 0.793 | 0.643 | 0.48 |
| gradient boosting | 0.845 | 0.740 | 0.506 | 0.817 | 0.625 | 0.24 |

At the default 0.5 cut-off the chosen model looks very different:

| Cut-off | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 0.50 | 0.806 | 0.679 | 0.505 | 0.579 |
| 0.24 (chosen on validation) | 0.740 | 0.506 | 0.817 | 0.625 |

That trade-off is the whole business argument. At 0.5 the model is 81% accurate
and misses 184 of the 372 customers who actually leave. At the chosen
cut-off it misses 68, at the cost of 297 false alarms. If a retention call is cheap
and a lost customer is not, the second row is the better product even though its
accuracy number is lower.

![Model comparison](reports/model_comparison.png)

![ROC curves](reports/roc_curves.png)

![Confusion matrix](reports/confusion_matrix.png)

Which set each number came from:

| Model | Validation ROC AUC (used to choose) | Test ROC AUC (reported) |
| --- | --- | --- |
| logistic regression | 0.851 | 0.843 |
| random forest | 0.857 | 0.848 |
| gradient boosting | 0.858 | 0.845 |

5-fold cross-validation on the training split, before any of that:

| Model | CV ROC AUC |
| --- | --- |
| logistic regression | 0.843 +/- 0.014 |
| random forest | 0.843 +/- 0.014 |
| gradient boosting | 0.844 +/- 0.015 |

The three models land within 0.005 of each other on the test set, which is the
honest read: on this data the choice of algorithm matters far less than the
features and the cut-off. The test ranking also differs slightly from the
validation ranking, the random forest being 0.003 ahead there. That gap is
noise, not a discovery, and it is why both columns are printed instead of only
the friendlier one.

## What drives churn

| Feature | Share of model weight |
| --- | --- |
| Contract_Month-to-month | 33.7% |
| tenure | 13.1% |
| TotalCharges | 11.2% |
| MonthlyCharges | 10.1% |
| TechSupport_No | 6.6% |
| InternetService_Fiber optic | 6.3% |
| OnlineSecurity_No | 5.8% |
| PaymentMethod_Electronic check | 4.3% |

A month-to-month contract, a short tenure, and no tech support or online
security are the strongest churn signals here. That is checkable by eye with a
`groupby`, which is the point: the model agrees with the obvious, and the
non-obvious part is how much each one is worth.

## How it works

```
data/telco_churn.csv
        |
        v
  churn/data.py         clean: TotalCharges text -> float, blanks -> monthly x tenure,
        |               Yes/No -> 1/0, drop customerID and duplicate rows
        v
  churn/features.py     ColumnTransformer: scale the 3 numeric columns,
        |               pass SeniorCitizen through, one-hot the 15
        |               categorical ones (45 encoded columns)
        v
  churn/train.py        60/20/20 stratified split
        |               5-fold CV on train, fit, tune the threshold on validation,
        |               pick the model on validation ROC AUC,
        |               then score the test set exactly once
        v
  models/*.joblib       three fitted pipelines + metrics.json
        |
        v
  app/server.py         FastAPI: /health /model-info /predict /predict/batch
        |
        v
  app/ui.py             Streamlit form that calls the API over HTTP
```

Everything the preprocessor learns is fitted inside the pipeline, on the
training fold only. That is what stops the scaler and the encoder from peeking
at validation and test rows.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m churn.train          # about 15 seconds, writes models/ and reports/
./run.sh                       # API on :8000, UI on :8501
```

Or run the two processes separately:

```bash
uvicorn app.server:app --reload --port 8000
streamlit run app/ui.py        # in a second terminal
```

Then open <http://127.0.0.1:8501> for the demo and
<http://127.0.0.1:8000/docs> for the generated API documentation.

The trained models are included, so `./run.sh` works without retraining.
Retraining overwrites them.

## API

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "gender": "Female", "senior_citizen": 0, "partner": "No", "dependents": "No",
    "tenure": 2, "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "Fiber optic", "online_security": "No",
    "online_backup": "No", "device_protection": "No", "tech_support": "No",
    "streaming_tv": "Yes", "streaming_movies": "Yes",
    "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 95.5, "total_charges": 191.0
  }'
```

```json
{
  "churn_probability": 0.8025,
  "will_churn": true,
  "threshold": 0.24,
  "risk_band": "high",
  "model": "gradient_boosting",
  "model_probabilities": {
    "logistic_regression": 0.887,
    "random_forest": 0.89,
    "gradient_boosting": 0.8025
  },
  "model_agreement": true
}
```

Every response carries all three models' probabilities, not just the winner's.
A disagreement between them is information: it is the difference between "this
account is going" and "the models cannot tell".

`total_charges` is optional. Omit it and the API uses `monthly_charges x tenure`,
the honest estimate for a customer who has not been billed yet.

Unknown categories, out-of-range numbers and extra fields are rejected with a
422 that names the field. Nothing reaches the model unvalidated.

## Tests

```bash
python -m pytest
```

18 tests, about 2 seconds:

* `tests/test_data.py`: the file loads, the 11 blank `TotalCharges` values are
  filled, no missing values survive cleaning, the split is disjoint and
  stratified.
* `tests/test_model.py`: all three models load, probabilities are in [0, 1], a
  new month-to-month customer scores higher than a loyal two-year one, a missing
  `total_charges` is derived correctly.
* `tests/test_api.py`: the endpoints answer through FastAPI's test client, and
  bad payloads get 422s (unknown category, out-of-range tenure, extra field).

## Layout

```
churnguard/
├── churn/                 importable package, no web code in it
│   ├── config.py          paths, column names, API field map
│   ├── data.py            load, clean, split
│   ├── features.py        the preprocessing pipeline
│   ├── models.py          the three candidates
│   ├── evaluate.py        metrics, threshold search, figures
│   ├── train.py           the training run
│   └── predict.py         loads artifacts, scores one customer
├── app/
│   ├── schemas.py         Pydantic models: the API contract
│   ├── server.py          FastAPI app
│   └── ui.py              Streamlit demo
├── tests/                 18 tests
├── data/                  the CSV plus its source
├── models/                fitted pipelines and metrics.json
├── reports/               the figures
├── docs/screenshots/      the UI as it actually runs
├── requirements.txt
├── run.sh                 both processes on one machine
├── Dockerfile             one container, API plus UI, built on python:3.12-slim
├── start-cloud.sh         the container entry point: API on localhost, UI on $PORT
├── render.yaml            Render blueprint (free plan, Singapore)
├── .streamlit/config.toml Streamlit theme and headless settings
├── .env.example
├── pytest.ini
└── README.md
```

## Decisions worth defending

**Why three models and not ten.** Three that fail in different ways: a linear
model, a bagged forest, a boosted one. When all three agree the answer is
probably right; when they disagree, that is worth knowing. A fourth similar
model would add runtime and no information.

**Why the threshold is not 0.5.** 0.5 is a default, not a decision. The
threshold was chosen on the validation split to maximise F1, then applied once
to the test set. Choosing it on the test set would have made the reported
numbers meaningless.

**Why `class_weight="balanced"` on two of them.** Churn is 26% of the data. Without
weighting, a model can be 73% accurate by always predicting "stays". The
weighted models trade some accuracy for recall, which is the point. Gradient
boosting is left unweighted on purpose, and the threshold search does that job
for it instead.

**Why accuracy is not the headline.** ROC AUC measures ranking quality across
every threshold, so it does not move when the cut-off changes. It is the right
number for comparing models; accuracy, precision and recall describe one
operating point.

**Why the model choice came from validation and not test.** The test set is the
final exam. Looking at it while choosing the model is how a project ends up with
a number it cannot reproduce on new data.

## Limits

* The data is a single snapshot of one telecom's customers. There is no time
  dimension, so this is not a forecast: it is a risk score for a customer at the
  moment the row was taken.
* Feature importance from a boosted tree says which features the model uses,
  not what happens if you change one. For "will a discount keep this customer",
  you need an experiment, not this model.
* 51% precision means about half of the flagged customers would not have left.
  That is fine for prioritising retention calls and not fine for treating a
  score as a fact about a person.
* No drift monitoring. A model trained on one year quietly rots; `metrics.json`
  records `trained_at_utc` for exactly that reason.
* The API has no auth, no rate limiting and no persistence. It is a portfolio
  service, not a production one.

## Data

The IBM Telco Customer Churn sample dataset: 7,043 rows, 21 columns, public and
free to use, no account needed. `data/DATA_SOURCE.md` has the URL and the
cleaning notes.

## What I would do next

1. Add drift checks: log the input distribution per week and alert when a
   feature moves more than a set amount.
2. Replace the F1 threshold search with an expected-value calculation, using
   the real cost of a retention offer against the value of a saved customer.
3. Add per-customer explanations with SHAP, so a support agent sees why an
   account is flagged instead of only how likely it is.

MIT licensed. See [LICENSE](LICENSE).
