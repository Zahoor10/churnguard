# Where this data comes from

**Dataset:** IBM Telco Customer Churn (sample)
**Source:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
**File in this project:** `data/telco_churn.csv`
**Rows:** 7,043 (7,021 after removing 22 exact duplicate rows)
**Columns:** 21 (20 features plus `Churn`)

IBM publishes this as a free sample dataset for churn examples. No account,
API key or sign-up is needed. It is a snapshot, not a live feed: the rows carry
no dates, so the file cannot be used for time-series work.

## What was cleaned, and why

| Issue in the file | What happens | Why |
| --- | --- | --- |
| `TotalCharges` is text, with 11 blank values | Converted to a number; blanks become `MonthlyCharges x tenure` | Those 11 rows all have `tenure = 0`, so they have not been billed yet. Dropping them would throw away 11 brand-new customers, the highest-risk group in the data. |
| `Churn` is `Yes` / `No` | Mapped to 1 / 0 | Needed for the classifier. |
| `customerID` | Dropped | An identifier, not a feature. Keeping it would let a model memorise rows. |
| 22 exact duplicate rows | Dropped | Exact duplicates add no information and inflate the score. |
| `SeniorCitizen` is already 0 / 1 | Left numeric | It is already binary, so one-hot encoding it would only add noise. |

After cleaning: 7,021 rows, 0 missing values, churn rate 26.5%.

## The columns

`gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`,
`MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`,
`DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`,
`Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`,
`TotalCharges`, and the target `Churn`.
