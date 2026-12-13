# Data

The raw data is not stored in this repository.

1. Download **Telco Customer Churn** from Kaggle:
   https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Save the file as `data/raw/Telco-Customer-Churn.csv`
   (the original file name is `WA_Fn-UseC_-Telco-Customer-Churn.csv`, so rename it).

## Data dictionary (summary)

| Variable | Description |
|---|---|
| customerID | Unique customer identifier (removed before modelling) |
| gender, SeniorCitizen, Partner, Dependents | Demographics |
| tenure | Months with the company |
| PhoneService, MultipleLines | Phone services |
| InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | Internet-related services |
| Contract, PaperlessBilling, PaymentMethod | Contract and billing |
| MonthlyCharges, TotalCharges | Charges |
| Churn | Target: did the customer leave in the last month (Yes/No) |
