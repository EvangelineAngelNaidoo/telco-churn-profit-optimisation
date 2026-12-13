[model_comparison_auc.csv](https://github.com/user-attachments/files/36283825/model_comparison_auc.csv)# Telco Customer Churn: Profit-Optimised Retention Targeting

> *"A GBM model identifies churners with an AUC of 0.87, and choosing the cutoff by expected profit instead of F1 increases simulated campaign profit by R280 on the test set."
>
> <img width="2100" height="1350" alt="profit_curve_test" src="https://github.com/user-attachments/assets/7f7964ff-b8fb-442a-8aa5-cb1ddeb98984" />
*

## 1. Business problem

A telecom provider loses customers every month. Retention offers (discounts, loyalty calls) cost money, so sending them to everyone is wasteful. The business needs to know **who to target**, and **how many customers to target** to make the most money from a retention campaign.

**Objectives**

1. Predict which customers are likely to churn.
2. Identify the main drivers of churn so the business can act on them.
3. Choose the decision cutoff that **maximises expected campaign profit**, not just a statistical metric.

## 2. Data

- **Source:** IBM Telco Customer Churn sample dataset ([Kaggle: blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))
- **Size:** ~7,000 customers, 20 predictors (demographics, services subscribed, contract and billing information)
- **Target:** `Churn` (Yes/No), about 26-27% of customers churned

## 3. Business assumptions

The cost and benefit values are **assumptions** for illustration. In a real project they would come from finance or marketing.

| Assumption | Value |
|---|---|
| Cost of one retention offer | R100 |
| Value of a retained customer | R1,200 |
| Proportion of churners who accept the offer | 30% |
| Expected profit, offer made to a true churner | 0.30 × R1,200 − R100 = **R260** |
| Expected loss, offer made to a non-churner | **−R100** |
| Break-even churn probability | ≈ 0.28 |

A sensitivity analysis on the retention rate is included:
| Retention_Rate | Best_Cutoff | Max_Profit |
|---|---|---|
| 0.1 | 0.78 | 280 |
| 0.2 | 0.38 | 31620 |
| 0.3 | 0.22 | 84800 |
| 0.4 | 0.22 | 144800 |
| 0.5 | 0.18 | 205100 |

## 4. Approach

1. **Data cleaning:** handled blank `TotalCharges` (new customers), recoded redundant categories ("No internet service"), converted types.
2. **EDA:** churn by contract, tenure, charges and internet service.
3. **Train/test split:** 70/30, stratified on the target.
4. **Preprocessing:** normalisation and dummy encoding with `recipes` (learned on the training set only).
5. **Class balancing:** compared no balancing, over-, under- and combined sampling using a base logistic regression and AUC. Balancing was evaluated using a base logistic regression. Test AUC ranged from 0.863 to 0.866 across techniques, a difference too small to be meaningful, so the original data was used. This also avoids distorting predicted probabilities, which the profit calculation depends on.
6. **Modelling (H2O):** logistic regression baseline and a tuned gradient boosting machine (5-fold CV grid search). Decision tree and random forest was used using rpart and h2o respectively.
7. **Probability correction** for balanced training data. Not needed for this datase but added in the code.
8. **Profit-optimal cutoff** using a custom metric in `cutpointr`, compared with F1-optimal and 0.5 cutoffs.
9. **Interpretation:** H2O variable importance and SHAP.

## 5. Results

*[Replace with your results after running the script.]*

**Model comparison (AUC)**

| Model | Train AUC | Test AUC |
|---|---|---|
| Logistic regression | 0.86 | 0.86 |
| GBM | 0.874 | 0.87 |
| DT | 0.874 | 0.87 |


[Uploa"model","auc_train","auc_test"
"LR",0.856905620089248,0.864924449161106
"GBM",0.874036743684955,0.872195269860521
"DT",0.714373764135921,0.709369314736204
ding model_comparison_auc.csv…]()

**Targeting strategy comparison (test set)**

| Strategy | Customers targeted | Profit (R) |
|---|---|---|
| Target nobody | 0 | 0 |
| Target everyone | | |
| Model at 0.5 cutoff | | |
| Model at F1-optimal cutoff | | |
| **Model at profit-optimal cutoff** | | |

## 6. Key insights: what drives churn?

*[Use your SHAP/variable importance output and EDA. Write in plain language, one insight per bullet, each linked to an action.]*

- Insight 1 → Recommended action
- Insight 2 → Recommended action
- Insight 3 → Recommended action

## 7. Recommendations

1. *[e.g. Target the top x% of customers by risk score with the retention offer.]*
2. *[e.g. Incentivise month-to-month customers to move to annual contracts.]*
3. *[e.g. Re-estimate the retention rate with a small pilot before a full rollout.]*

## 8. Limitations and next steps

- Cost, value and retention-rate figures are assumptions. The sensitivity analysis shows how results change if they are wrong.
- The cutoff was selected on training-set predictions; a separate validation set would be a stricter approach.
- The dataset is a cross-sectional snapshot, so it cannot show *when* customers are likely to churn. Survival analysis would address this.
- **Next steps:** add random forest / neural network / stacked ensemble; replicate in Python (scikit-learn); build a Shiny or Tableau dashboard of customer risk scores.

## 9. How to run

1. Download the dataset (see `data/README.md`) and save it as `data/raw/Telco-Customer-Churn.csv`.
2. Open the project folder in RStudio (so that the working directory is the project root).
3. Install the required packages:
   ```r
   install.packages(c("readr","dplyr","tidyr","ggplot2","caTools","caret",
                      "pROC","recipes","ROSE","h2o","cutpointr","scales"))
   ```
4. Run `R/01_churn_modelling.R`. H2O requires Java to be installed.

## 10. Repository structure

```
telco-churn-profit-optimisation/
├── README.md
├── .gitignore
├── data/
│   ├── README.md          # how to get the data
│   └── raw/               # place the CSV here (not tracked by git)
├── R/
│   └── 01_churn_modelling.R
└── outputs/
    ├── figures/           # EDA, ROC, profit curve, SHAP plots
    └── tables/            # model comparison, strategy comparison, sensitivity
```

## Tools

R · H2O (GLM, GBM) · recipes · caret · pROC · cutpointr · ggplot2

## Author

Evangeline Angel Naidoo · [LinkedIn](https://www.linkedin.com/in/evangeline-angel-naidoo-338412207/)
