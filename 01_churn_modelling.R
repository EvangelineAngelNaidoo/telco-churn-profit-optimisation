############################################################################# 
# Telco Customer Churn: Profit-Optimised Retention Targeting                #
# Models: Logistic regression (baseline) and GBM (H2O)                      #
#############################################################################

# BUSINESS PROBLEM: A telecom provider loses customers every month. A retention offer costs
# money, so it should only go to customers who are likely to leave. The goal is not just to
# predict churn, but to choose the cutoff that MAXIMISES EXPECTED PROFIT of the campaign.

# Data: IBM Telco Customer Churn (Kaggle: blastchar/telco-customer-churn)
# Download the CSV and save it as: data/raw/Telco-Customer-Churn.csv
# Run this script with the project folder as the working directory (open the project in RStudio).

# ----------------------------------------------------------------------------- #
# 0. Load Libraries -----------------------------------------------------------
# ----------------------------------------------------------------------------- # 

library(readr)    # to import the CSV file
library(dplyr)    # for data manipulation and preprocessing
library(tidyr)    # for reshaping data
library(ggplot2)  # for plots
library(caTools)  # for splitting into train and test sets
library(caret)    # used for performance metric functions
library(cutpointr) # for finding the optimal cutoff
library(pROC)     # used for obtaining AUC
library(recipes)  # a package from tidymodels to preprocess data
library(ROSE)     # used for over- and under-sampling
library(h2o)
library(rpart)
library(rpart.plot)

# this is to turn scientific notation off so the output is easier to interpret:
options(scipen = 999) # turn back on by changing to 0

# create folders for saving results (does nothing if they already exist):
dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("outputs/tables", recursive = TRUE, showWarnings = FALSE)

# ----------------------------------------------------------------------------- #
# 1. Setup & User Parameters -------------------------------------------------- 
# ----------------------------------------------------------------------------- #

# User-specified parameters
seed = 2026        # Seed for reproducibility
train_frac <- 0.7  # Proportion of data in training set
metric <- "auc"    # Metric used to tune the models in H2O: "auc", "aucpr", "logloss"
folds <- 5         # for 5-fold CV, or change to 10

# ------------------ BUSINESS ASSUMPTIONS (change these and re-run!) ------------------ #
# These are ASSUMED values for illustration. In a real project they come from the business.
# The values are in rand (R).

cost_offer     <- 100   # cost of a retention offer made to ONE customer (discount, call, etc.)
value_saved    <- 1200  # value of a customer who is retained (e.g. margin over the next 12 months)
retention_rate <- 0.30  # proportion of true churners who accept the offer and stay

# Expected profit per customer, relative to doing nothing (doing nothing = R0):
#   True positive  (TP): offered to a customer who WAS going to leave -> retention_rate * value_saved - cost_offer
#   False positive (FP): offered to a customer who was NOT going to leave -> -cost_offer (wasted)
#   False negative (FN) and True negative (TN): no offer made -> R0 relative to doing nothing

gain_tp <- retention_rate * value_saved - cost_offer
gain_fp <- -cost_offer

# The break-even probability: target a customer only if p * gain_tp + (1 - p) * gain_fp > 0
breakeven_p <- cost_offer / (gain_tp + cost_offer)
breakeven_p

# ----------------------------------------------------------------------------- #
# 2. Load, Inspect and Format Data ------------------------------------------------------
# ----------------------------------------------------------------------------- #

telco <- Telco_customer_churn
telco <- data.frame(telco)

# look at the properties of the data
str(telco)
summary(telco)
colnames(telco) <- make.names(colnames(telco))
names(telco) <- gsub("[ .]", "", names(telco))

# The customerID is an identifier. It contains no meaningful information for modelling so we remove it:
telco$customerID <- NULL

# TotalCharges can be imported as text/with missing values for customers with tenure = 0 (brand new customers, they have not been billed yet). Let's make sure it is numeric and set these to 0:

telco$TotalCharges <- as.numeric(telco$TotalCharges)
sum(is.na(telco$TotalCharges)) # how many are missing?
telco$TotalCharges[is.na(telco$TotalCharges)] <- 0

# SeniorCitizen is coded as 0/1 but is a categorical variable:
telco$SeniorCitizen <- ifelse(telco$SeniorCitizen %in% c(1, "Yes"), "Yes", "No")

# Some categories repeat information already contained in another variable, e.g. "No internet service" is implied by InternetService = "No". We combine them with "No":

telco <- telco %>%
  mutate(across(c(MultipleLines, OnlineSecurity, OnlineBackup, DeviceProtection,
                  TechSupport, StreamingTV, StreamingMovies),
                ~ ifelse(. %in% c("No internet service", "No phone service"), "No", .)))

# Change all character variables to factors:
telco <- telco %>%
  mutate(across(where(is.character), as.factor))

summary(telco)

# Check for any other missing values:
colSums(is.na(telco))

telco <- telco %>%
  select(-any_of(c("CustomerID", "customerID", "Count", "Country", "State", "City", "ZipCode",
                   "LatLong", "Latitude", "Longitude", "ChurnValue", "ChurnScore",
                   "CLTV", "ChurnReason")))
names(telco)   # should show 20 predictors + Churn
# ----------------------------------------------------------------------------- #
# 3. Specify df and target --------------------------------------------------- 
# ----------------------------------------------------------------------------- #

df <- telco

target <- "ChurnLabel"

summary(df[[target]])

# NOTE: the class labels for the target are "Yes" and "No". Let's change them to 1 and 0 to use our generic code:
# (levels are set explicitly so "0" is the reference/negative class and "1" is the positive class)

df[[target]] <- factor(ifelse(df[[target]] == "Yes", "1", "0"), levels = c("0", "1"))

# check to make sure the change has been implemented:
summary(df[[target]])

# class distribution (is there class imbalance?):
round(prop.table(table(df[[target]])) * 100, 2)

# ----------------------------------------------------------------------------- #
# 4. Exploratory Data Analysis (EDA) ------------------------------------------
# ----------------------------------------------------------------------------- #

# EDA is done BEFORE splitting only for the overall picture. No modelling decisions should be based on the test set. 

# Churn rate by contract type
p_contract <- df %>%
  group_by(Contract) %>%
  summarise(churn_rate = mean(ChurnLabel == "1")) %>%
  ggplot(aes(x = Contract, y = churn_rate)) +
  geom_col(fill = "steelblue") +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Churn rate by contract type", x = NULL, y = "Churn rate") +
  theme_minimal()
p_contract
ggsave("outputs/figures/eda_churn_by_contract.png", p_contract, width = 6, height = 4, dpi = 300)

# Tenure distribution by churn status
p_tenure <- ggplot(df, aes(x = TenureMonths, fill = ChurnLabel)) +
  geom_histogram(bins = 30, position = "identity", alpha = 0.6) +
  labs(title = "Tenure (months) by churn status", x = "Tenure (months)", y = "Customers") +
  theme_minimal()
p_tenure
ggsave("outputs/figures/eda_tenure_by_churn.png", p_tenure, width = 6, height = 4, dpi = 300)

# Monthly charges by churn status
p_charges <- ggplot(df, aes(x = ChurnLabel, y = MonthlyCharges, fill = ChurnLabel)) +
  geom_boxplot(show.legend = FALSE) +
  labs(title = "Monthly charges by churn status", x = "Churn (0 = stayed, 1 = left)", y = "Monthly charges (R)") +
  theme_minimal()
p_charges
ggsave("outputs/figures/eda_monthly_charges_by_churn.png", p_charges, width = 6, height = 4, dpi = 300)

p_internet <- df %>%
  group_by(InternetService) %>%
  summarise(churn_rate = mean(ChurnLabel == "1")) %>%
  ggplot(aes(x = InternetService, y = churn_rate)) +
  geom_col(fill = "steelblue") +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Churn rate by contract type", x = NULL, y = "Churn rate") +
  theme_minimal()
p_internet


# ----------------------------------------------------------------------------- #
# 5. Train/Test Split --------------------------------------------------------- 
# ----------------------------------------------------------------------------- #

set.seed(seed)

# stratified sampling is used to maintain the proportion of class labels in your training and test sets:
split = sample.split(df[[target]], SplitRatio = train_frac) # train_frac was specified under the setup above 

training_set = subset(df, split == TRUE) 
test_set = subset(df, split == FALSE)

round(prop.table(table(training_set[[target]])) * 100, 2)
round(prop.table(table(test_set[[target]])) * 100, 2)

# ----------------------------------------------------------------------------- #
# 6. Data preprocessing  ------------------------------------------------------
# ----------------------------------------------------------------------------- #

## NOTE: For SVMs and NNs AND ensemble models, the data MUST be pre-processed (scaled, centered AND dummy variables). We do it for all models so that they are compared on the same data.

# 1. define the model so that the function knows what is the target (this defines the recipe)
rec <- recipe(as.formula(paste(target, "~ .")), 
              data = training_set) %>%
  
  # Scale and center all numeric predictors
  step_normalize(all_numeric_predictors()) %>%
  
  # Dummy encode categorical predictors 
  step_dummy(all_nominal_predictors(), one_hot = FALSE)

# 2. Prep the recipe (the means, sds and categories are learned from the TRAINING set only)
rec_prep <- prep(rec)

# 3. Apply (bake) the prepped recipe on the training set 
train_processed <- bake(rec_prep, new_data = training_set)

# fix any names of columns which may include a space or special character:
colnames(train_processed) <- make.names(colnames(train_processed))

# 4. Apply (bake) the same transformations to the test set
test_processed <- bake(rec_prep, new_data = test_set)

colnames(test_processed) <- make.names(colnames(test_processed))

# The names of the predictors have changed because of the dummy variable encoding, so we extract the final names:
predictors <- setdiff(names(train_processed), target)

# ----------------------------------------------------------------------------- #
# 7. Balancing of the training set ---------------------------------------------
# ----------------------------------------------------------------------------- #

# The churn rate is about 26-27% which is a MODERATE imbalance (not as severe as fraud data). We still compare balancing to the original (unbalanced) data using a simple base model (logistic regression) and AUC.

# Balancing is applied to the TRAINING set only, AFTER preprocessing. The test set is never balanced!

# Over-sampling: duplicate minority cases until classes are equal
total_over <- sum(train_processed[[target]] == "0")
train_over_data <- ovun.sample(as.formula(paste(target, "~ .")),
                               data = train_processed, method = "over",
                               N = 2 * total_over, seed = seed)$data

# Under-sampling: randomly remove majority cases until classes are equal
total_under <- sum(train_processed[[target]] == "1")
train_under_data <- ovun.sample(as.formula(paste(target, "~ .")),
                                data = train_processed, method = "under",
                                N = 2 * total_under, seed = seed)$data

# Combination of over and under
train_both_data <- ovun.sample(as.formula(paste(target, "~ .")),
                               data = train_processed, method = "both",
                               N = nrow(train_processed), p = 0.5, seed = seed)$data

# The original data (no balancing) is called train_original_data:
train_original_data <- train_processed

# TO DO (optional): add SMOTE using the UBL package, as done in practical 2.

# ----------------------------------------------------------------------------- #
# 8. Initialize H2O -----------------------------------------------------------
# ----------------------------------------------------------------------------- #

h2o.init()

test_h2o <- as.h2o(test_processed)

# ----------------------------------------------------------------------------- #
# 9. Compare balancing techniques with a base LR model -------------------------
# ----------------------------------------------------------------------------- #

# Instead of re-running the code manually for each data set (as in the prac), we loop through the names of the training sets. The result is the same.

technique_names <- c("train_original_data", "train_over_data", "train_under_data", "train_both_data")

Performance_comparison <- data.frame()

for (train_set_name in technique_names) {
  
  # get() uses the name of the data set to access the actual data frame
  training_set_final <- get(train_set_name)
  balanced_train_h2o <- as.h2o(training_set_final)
  
  LR_base <- h2o.glm(
    x = predictors,
    y = target,
    training_frame = balanced_train_h2o,
    family = "binomial",
    lambda = 0
  )
  
  # predicted probabilities for class 1 (column 3)
  probs_train <- as.data.frame(h2o.predict(LR_base, balanced_train_h2o))[, 3]
  probs_test <- as.data.frame(h2o.predict(LR_base, test_h2o))[, 3]
  
  auc_train <- as.numeric(auc(roc(training_set_final[[target]], probs_train, quiet = TRUE)))
  auc_test <- as.numeric(auc(roc(test_processed[[target]], probs_test, quiet = TRUE)))
  
  Performance_comparison <- rbind(Performance_comparison,
                                  data.frame(technique = train_set_name, dataset = "train", auc = auc_train),
                                  data.frame(technique = train_set_name, dataset = "test", auc = auc_test))
}

print(Performance_comparison)
write.csv(Performance_comparison, "outputs/tables/balancing_comparison.csv", row.names = FALSE)
# Choose the technique based on the highest TEST AUC (if the differences are tiny, prefer the simplest option: no balancing)
#the AUC are very similar no balancing required
# ----------------------------------------------------------------------------- #
# 10. Specify the final training set ------------------------------------------
# ----------------------------------------------------------------------------- #

# Change this to the name of the best technique from the comparison above:
final_train_name <- "train_original_data"

training_set_final <- get(final_train_name)
train_h2o <- as.h2o(training_set_final)

# ----------------------------------------------------------------------------- #
# 11. Model 1: Logistic regression (baseline) ---------------------------------
# ----------------------------------------------------------------------------- #

LR <- h2o.glm(
  x = predictors,
  y = target,
  training_frame = train_h2o,
  family = "binomial",
  lambda = 0,
  compute_p_values = TRUE,
  seed = seed
)

# the coefficients table is useful for interpretation (odds ratios = exp(coefficient)):
LR@model$coefficients_table

########## --> Extract predicted probabilities ----

preds_LR_train <- as.data.frame(h2o.predict(LR, train_h2o))
preds_LR_test <- as.data.frame(h2o.predict(LR, test_h2o))

# Append column 3 (predicted probabilities for class label = 1) to training and test sets:
train_LR_pred <- cbind(training_set_final, setNames(preds_LR_train[, 3, drop = FALSE], "pred_prob"))
test_LR_pred <- cbind(test_processed, setNames(preds_LR_test[, 3, drop = FALSE], "pred_prob"))

# ----------------------------------------------------------------------------- #
# 12. Model 2: Gradient boosting machine (GBM) --------------------------------
# ----------------------------------------------------------------------------- #

# Define hyperparameter grid (uncomment or comment as required, remember the comma after each line)
hyper_params_gbm <- list(
  ntrees = c(50, 100, 200),
  max_depth = c(3, 5, 7),
  learn_rate = c(0.05, 0.1),
  sample_rate = c(0.8, 1)
)

h2o.rm("gbm_grid") # remove anything stored in this grid ID (will give a harmless message the first time)

grid_search_gbm <- h2o.grid(
  algorithm = "gbm",
  grid_id = "gbm_grid",
  x = predictors,
  y = target,
  training_frame = train_h2o,
  hyper_params = hyper_params_gbm,
  search_criteria = list(strategy = "Cartesian"),
  nfolds = folds,
  seed = seed
)

# View grid sorted by metric of choice to be maximized (if metric should be minimized, e.g. logloss, then change decreasing = FALSE)
grid_results_gbm <- h2o.getGrid(grid_id = "gbm_grid",
                                sort_by = metric,
                                decreasing = TRUE)
print(grid_results_gbm)

# extract best model and its hyperparameters
best_model_gbm <- h2o.getModel(grid_results_gbm@model_ids[[1]])
best_params_gbm <- best_model_gbm@allparameters

# Build and train the GBM based on the tuned hyperparameters:
gbm <- h2o.gbm(
  x = predictors,
  y = target,
  training_frame = train_h2o,
  ntrees = best_params_gbm$ntrees,
  max_depth = best_params_gbm$max_depth,
  learn_rate = best_params_gbm$learn_rate,
  sample_rate = best_params_gbm$sample_rate,
  nfolds = folds,
  seed = seed
)

h2o.performance(gbm, xval = TRUE) # view cross-validated model performances

########## --> Extract predicted probabilities ----

preds_gbm_train <- as.data.frame(h2o.predict(gbm, train_h2o))
preds_gbm_test <- as.data.frame(h2o.predict(gbm, test_h2o))

train_gbm_pred <- cbind(training_set_final, setNames(preds_gbm_train[, 3, drop = FALSE], "pred_prob"))
test_gbm_pred <- cbind(test_processed, setNames(preds_gbm_test[, 3, drop = FALSE], "pred_prob"))

# TO DO: add more models for comparison (e.g. random forest with h2o.randomForest, neural network with h2o.deeplearning, or a stacked ensemble as in practical 4).

# ----------------------------------------------------------------------------- #
# 13. Model 3: Decision Tree -------------------------------------------------
# ----------------------------------------------------------------------------- #

set.seed(seed)


DT_rpart <- rpart(
  as.formula(paste(target, "~ .")),
  data = training_set_final,
  method = "class", # for classification
  xval = folds, # CV 
  control = rpart.control(
    #cp = 0.02,             # complexity parameter for pruning
    minsplit = 20,         # minimum observations to attempt a split
    maxdepth = 4           # maximum depth
  )
) # default attribute selection measure is Gini Index

DT_rpart # run this to see information about the fitted tree

printcp(DT_rpart)

########## --> Extract predicted probabilities ----

pred_prob_DT_train <- predict(DT_rpart, newdata = training_set_final, type = "prob")
pred_prob_DT_test <- predict(DT_rpart, newdata = test_processed, type = "prob")

train_DT_rpart <- cbind(training_set_final, setNames(data.frame(pred_prob_DT_train[, 2]), "pred_prob"))
test_DT_rpart <- cbind(test_set,setNames(data.frame(pred_prob_DT_test[, 2]), "pred_prob"))

# ----------------------------------------------------------------------------- #
# 14. Model 4: Random Forest --------------------------------------------------
# ----------------------------------------------------------------------------- #

#Define hyperparameter grid
hyper_params_drf <- list(
  ntrees = c(100, 200),
  max_depth = c(8, 12),
  sample_rate = c(0.6, 0.8)
)

h2o.rm("drf_grid") # remove anything stored in this grid ID 

# Perform grid search using H2OGrid
grid_search_drf <- h2o.grid(
  algorithm = "drf",
  grid_id = "drf_grid",
  x = predictors,
  y = target,
  training_frame = train_h2o,
  hyper_params = hyper_params_drf,
  search_criteria = list(strategy = "Cartesian"),
  nfolds = folds,
  seed = seed
)

# View grid sorted by metric of choice to be maximized (if metric should be minimized, then change decreasing = FALSE)
grid_results_drf <- h2o.getGrid(grid_id = "drf_grid", 
                                sort_by = metric, 
                                decreasing = TRUE)

print(grid_results_drf)

# View grid sorted by metric of choice to be maximized (if metric should be minimized, then change decreasing = FALSE)
grid_results_drf <- h2o.getGrid(grid_id = "drf_grid", 
                                sort_by = metric, 
                                decreasing = TRUE)

# extract best model
best_model_drf <- h2o.getModel(grid_results_drf@model_ids[[1]])
best_params_drf <- best_model_drf@allparameters
print(best_params_drf)


# Build and train the drf model based on the tuned hyperparameters:
drf <- h2o.randomForest(
  x = predictors,
  y = target,
  ntrees = best_params_drf$ntrees,
  max_depth = best_params_drf$max_depth,
  min_rows = best_params_drf$min_rows,
  sample_rate = best_params_drf$sample_rate,
  col_sample_rate_per_tree = best_params_drf$col_sample_rate_per_tree,
  training_frame = train_h2o,
  nfold =folds,
  seed=seed,
  keep_cross_validation_predictions = TRUE ### this option is so that we can use this model in stacking
)

h2o.performance(drf) # view cross-validated model performances


########## --> Extract predicted probabilities ----

# Save predicted probabilities
preds_drf_train <- h2o.predict(drf, train_h2o)
preds_drf_test <- h2o.predict(drf, test_h2o)

# Convert predictions to R data.frames to extract from H2O environment:
preds_drf_train <- as.data.frame(preds_drf_train)
preds_drf_test <- as.data.frame(preds_drf_test)

# Append column 3 (predicted probabilities for class label = 1) to original training and test sets as usual:

train_drf_pred <- cbind(training_set_final,
                        setNames(preds_drf_train[, 3, drop = FALSE], "pred_prob")) 

test_drf_pred <- cbind(test_set, 
                       setNames(preds_drf_test[, 3, drop = FALSE], "pred_prob"))  


# ----------------------------------------------------------------------------- #
# 13. Compare models using AUC ------------------------------------------------
# ----------------------------------------------------------------------------- #

model_list <- list(LR = list(train = train_LR_pred, test = test_LR_pred),
                   GBM = list(train = train_gbm_pred, test = test_gbm_pred),
                   DT = list(train = train_DT_rpart, test = test_DT_rpart),
                   RF = list(train = train_drf_pred, test = test_drf_pred)
                   
                   )

model_comparison <- data.frame()

for (m in names(model_list)) {
  roc_train <- roc(model_list[[m]]$train[[target]], model_list[[m]]$train$pred_prob, quiet = TRUE)
  roc_test <- roc(model_list[[m]]$test[[target]], model_list[[m]]$test$pred_prob, quiet = TRUE)
  model_comparison <- rbind(model_comparison,
                            data.frame(model = m, auc_train = as.numeric(auc(roc_train)),
                                       auc_test = as.numeric(auc(roc_test))))
}



print(model_comparison)
write.csv(model_comparison, "outputs/tables/model_comparison_auc.csv", row.names = FALSE)

# ROC curves on the test set:
png("outputs/figures/roc_curves_test.png", width = 1800, height = 1500, res = 300)
plot(roc(test_LR_pred[[target]], test_LR_pred$pred_prob, quiet = TRUE), col = "steelblue", main = "ROC curves (test set)")
plot(roc(test_gbm_pred[[target]], test_gbm_pred$pred_prob, quiet = TRUE), col = "darkorange", add = TRUE)
legend("bottomright", legend = c("LR", "GBM"), col = c("steelblue", "darkorange"), lwd = 2)
dev.off()

# ----------------------------------------------------------------------------- #
# 14. Correcting probabilities if over- or under-sampling was used -------------
# ----------------------------------------------------------------------------- #

# The profit calculation depends on the MAGNITUDE of the predicted probabilities, so if the training set was balanced, the probabilities must be corrected back to reflect the real churn rate (see practical 2). If no balancing was used, the correction does not change the probabilities. 

# True class proportion from the ORIGINAL training set (before balancing)
#p_1 <- prop.table(table(train_processed[[target]]))["1"]

# Class proportion AFTER balancing
#p_asterisk_1 <- prop.table(table(training_set_final[[target]]))["1"]

#probs_correction <- function(predicted_probs, p_1, p_asterisk_1) {
#  numerator <- predicted_probs * (p_1 / p_asterisk_1)
#  denominator <- numerator + (1 - predicted_probs) * ((1 - p_1) / (1 - p_asterisk_1))
#  return(numerator / denominator)
#}

# ---------> Select the model to take forward (change to "LR" or "GBM"):
chosen_model <- "GBM"

train_results_df <- model_list[[chosen_model]]$train
test_results_df <- model_list[[chosen_model]]$test

#train_results_df$pred_prob <- probs_correction(train_results_df$pred_prob, p_1, p_asterisk_1)
#test_results_df$pred_prob <- probs_correction(test_results_df$pred_prob, p_1, p_asterisk_1)

# ----------------------------------------------------------------------------- #
# 15. Optimal cutoff based on PROFIT ------------------------------------------
# ----------------------------------------------------------------------------- #

# In practical 5 we maximised metrics such as F1 or Youden. Here we create a CUSTOM metric function for cutpointr that returns the expected campaign profit at each possible cutoff. 
# cutpointr passes in the counts of true positives (tp), false positives (fp), true negatives (tn) and false negatives (fn) for each cutoff:

profit_metric <- function(tp, fp, tn, fn, ...) {
  profit <- tp * gain_tp + fp * gain_fp
  return(matrix(profit, ncol = 1, dimnames = list(NULL, "profit")))
}

# NOTE: In practical 5 the cutoff was found using the test set predictions. To avoid using the test set to make a modelling decision (which makes the test results optimistic), we find the cutoff using the TRAINING set predictions and then evaluate it on the test set.
# A stricter alternative is to hold out a separate validation set, or to use the cross-validated predictions.

cp_profit <- cutpointr(train_results_df$pred_prob,
                       train_results_df[[target]],
                       pos_class = "1",
                       neg_class = "0",
                       direction = ">=",
                       method = maximize_metric,
                       metric = profit_metric)

summary(cp_profit)

threshold_profit <- cp_profit$optimal_cutpoint
threshold_profit
breakeven_p # compare: the optimal cutoff should be in the region of the break-even probability

# For comparison, the cutoff that maximises F1 (a "generic" metric that ignores costs):
cp_f1 <- cutpointr(train_results_df$pred_prob,
                   train_results_df[[target]],
                   pos_class = "1",
                   neg_class = "0",
                   direction = ">=",
                   method = maximize_metric,
                   metric = F1_score)

threshold_f1 <- cp_f1$optimal_cutpoint

# Profit curve on the TEST set across all cutoffs (visual check that the chosen cutoff makes sense):
cutoffs <- seq(0.01, 0.99, by = 0.01)

profit_curve <- data.frame(
  cutoff = cutoffs,
  profit = sapply(cutoffs, function(thr) {
    pred <- test_results_df$pred_prob >= thr
    actual <- test_results_df[[target]] == "1"
    sum(pred & actual) * gain_tp + sum(pred & !actual) * gain_fp
  })
)

p_profit <- ggplot(profit_curve, aes(x = cutoff, y = profit)) +
  geom_line(linewidth = 1, colour = "steelblue") +
  geom_vline(xintercept = threshold_profit, linetype = "dashed", colour = "darkgreen") +
  geom_vline(xintercept = threshold_f1, linetype = "dashed", colour = "firebrick") +
  labs(title = "Expected campaign profit by cutoff (test set)",
       subtitle = "Green = profit-optimal cutoff, red = F1-optimal cutoff",
       x = "Cutoff (predicted churn probability)", y = "Profit (R)") +
  theme_minimal()
p_profit
ggsave("outputs/figures/profit_curve_test.png", p_profit, width = 7, height = 4.5, dpi = 300)

# ----------------------------------------------------------------------------- #
# 16. Confusion matrices and business impact ---------------------------------
# ----------------------------------------------------------------------------- #

########## --> Determine the predicted class labels using the profit-optimal cutoff ----

train_results_df$pred_class <- factor(ifelse(train_results_df$pred_prob >= threshold_profit, "1", "0"), levels = c("0", "1"))
test_results_df$pred_class <- factor(ifelse(test_results_df$pred_prob >= threshold_profit, "1", "0"), levels = c("0", "1"))

########## --> Obtain confusion matrix and model performance ----

# training set (predicted classes first then actual classes)
caret::confusionMatrix(train_results_df$pred_class, train_results_df[[target]],
                       positive = "1", mode = "everything")

# test set
cm_test <- caret::confusionMatrix(test_results_df$pred_class, test_results_df[[target]],
                                  positive = "1", mode = "everything")
cm_test

# ---------- Business impact on the TEST set: compare targeting strategies ----------

calc_profit <- function(pred_class, actual) {
  tp <- sum(pred_class == "1" & actual == "1")
  fp <- sum(pred_class == "1" & actual == "0")
  tp * gain_tp + fp * gain_fp
}

actual_test <- test_results_df[[target]]

strategy_comparison <- data.frame(
  strategy = c("Target nobody",
               "Target everyone",
               "Model at 0.5 cutoff",
               "Model at F1-optimal cutoff",
               "Model at profit-optimal cutoff"),
  customers_targeted = c(0,
                         length(actual_test),
                         sum(test_results_df$pred_prob >= 0.5),
                         sum(test_results_df$pred_prob >= threshold_f1),
                         sum(test_results_df$pred_prob >= threshold_profit)),
  profit = c(0,
             calc_profit(factor(rep("1", length(actual_test)), levels = c("0", "1")), actual_test),
             calc_profit(factor(ifelse(test_results_df$pred_prob >= 0.5, "1", "0"), levels = c("0", "1")), actual_test),
             calc_profit(factor(ifelse(test_results_df$pred_prob >= threshold_f1, "1", "0"), levels = c("0", "1")), actual_test),
             calc_profit(test_results_df$pred_class, actual_test))
)

strategy_comparison$profit <- round(strategy_comparison$profit, 0)
print(strategy_comparison)
write.csv(strategy_comparison, "outputs/tables/strategy_comparison.csv", row.names = FALSE)

# Save the full set of classification metrics:
write.csv(as.data.frame(t(cm_test$byClass)), "outputs/tables/test_performance_metrics.csv", row.names = FALSE)

# ----------------------------------------------------------------------------- #
# 17. Sensitivity analysis: what if the assumptions are wrong? -----------------
# ----------------------------------------------------------------------------- #

# The retention rate is the most uncertain assumption. How does the optimal cutoff and profit change if the offer succeeds 10%, 20%, 30%, 40% or 50% of the time?

sensitivity <- data.frame()

for (rr in c(0.1, 0.2, 0.3, 0.4, 0.5)) {
  g_tp <- rr * value_saved - cost_offer
  
  profits <- sapply(cutoffs, function(thr) {
    pred <- test_results_df$pred_prob >= thr
    actual <- test_results_df[[target]] == "1"
    sum(pred & actual) * g_tp + sum(pred & !actual) * gain_fp
  })
  
  sensitivity <- rbind(sensitivity,
                       data.frame(retention_rate = rr,
                                  best_cutoff = cutoffs[which.max(profits)],
                                  max_profit = max(profits)))
}

print(sensitivity)
write.csv(sensitivity, "outputs/tables/sensitivity_retention_rate.csv", row.names = FALSE)

# ----------------------------------------------------------------------------- #
# 18. Variable importance and SHAP (what drives churn?) -----------------------
# ----------------------------------------------------------------------------- #

# H2O variable importance for the GBM:
var_imp <- h2o.varimp(gbm)
View(var_imp)

quartz()                   # opens a separate plot window on a Mac
# SHAP summary plot (ALWAYS use the TEST set for SHAP values):
h2o.varimp_plot(gbm)

png("outputs/figures/gbm_variable_importance.png", width = 2000, height = 1400, res = 300)
h2o.varimp_plot(gbm)
dev.off()

graphics.off()
shap_plot <- h2o.shap_summary_plot(gbm, test_h2o)
shap_plot
ggsave("outputs/figures/shap_summary.png", shap_plot, width = 8, height = 6, dpi = 300)

# TO DO: interpret the top 5 drivers of churn in plain language in the README (e.g. "month-to-month contracts and short tenure strongly increase churn risk") and link them to a retention action.

# ----------------------------------------------------------------------------- #
# 19. Save final objects ------------------------------------------------------
# ----------------------------------------------------------------------------- #

# Save results (not the large H2O objects) so the analysis can be reloaded later:
save(training_set, test_set, test_results_df, threshold_profit, strategy_comparison,
     file = "outputs/churn_results.RData")

# Save the final H2O model (uncomment to use):
# h2o.saveModel(gbm, path = "outputs/", force = TRUE)

############## Shut down H2O cluster so it doesn't use up any more resources ############

h2o.shutdown(prompt = FALSE)
