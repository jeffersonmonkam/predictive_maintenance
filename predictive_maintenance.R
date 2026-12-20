################################################################################
# HarvardX PH125.9x Data Science: Capstone - Choose Your Own Project
# Predicting machine failures from process measurements (AI4I 2020 dataset)
# Author: Jefferson Monkam Tchayo
#
# Run from the project folder: source("predictive_maintenance.R")
# Run time: about 1 to 2 minutes. All paths are relative.
# Output: results/report_results.rds (read by predictive_maintenance_report.Rmd)
#         figures/*.png (used in the README)
################################################################################


# 1. Packages -------------------------------------------------------------------

packages <- c("tidyverse", "caret", "ranger", "xgboost", "pROC", "PRROC", "scales")
for (p in packages) {
  if (!require(p, character.only = TRUE))
    install.packages(p, repos = "http://cran.us.r-project.org")
}
library(tidyverse)
library(caret)
library(ranger)
library(xgboost)
library(pROC)
library(PRROC)
library(scales)

dir.create("data", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)


# 2. Download the data ----------------------------------------------------------

# AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (id 601)
# https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
data_url <- "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
csv_file <- file.path("data", "ai4i2020.csv")

if (!file.exists(csv_file)) {
  options(timeout = 120)
  zip_file <- file.path("data", "ai4i2020.zip")
  download.file(data_url, zip_file, mode = "wb")
  unzip(zip_file, files = "ai4i2020.csv", exdir = "data")
}

raw <- read_csv(csv_file, show_col_types = FALSE)


# 3. Cleaning and checks --------------------------------------------------------

# Short column names. The five failure-mode flags (TWF, HDF, PWF, OSF, RNF)
# describe HOW a machine failed. They are only known after the failure, so they
# are kept for exploration and evaluation but are NEVER given to the models.
machines <- raw %>%
  rename(udi = UDI, product_id = `Product ID`, type = Type,
         air_temp = `Air temperature [K]`, process_temp = `Process temperature [K]`,
         rpm = `Rotational speed [rpm]`, torque = `Torque [Nm]`,
         tool_wear = `Tool wear [min]`, failure = `Machine failure`)

checks <- list(
  n_rows        = nrow(machines),
  n_missing     = sum(is.na(machines)),
  n_duplicates  = sum(duplicated(select(machines, -udi, -product_id))),
  n_failures    = sum(machines$failure),
  # rows labelled as failures without any failure mode, and the reverse
  fail_no_mode  = sum(machines$failure == 1 &
                        rowSums(select(machines, TWF:RNF)) == 0),
  mode_no_fail  = sum(machines$failure == 0 &
                        rowSums(select(machines, TWF:RNF)) > 0)
)
print(checks)

# Engineered features, each one a fixed physical formula (no fitted parameter):
#   temp_diff : process minus air temperature (K), drives heat dissipation
#   power     : mechanical power in watts, torque x angular speed
#   strain    : tool wear x torque (min*Nm), drives overstrain failures
machines <- machines %>%
  mutate(type      = factor(type, levels = c("L", "M", "H")),
         temp_diff = process_temp - air_temp,
         power     = torque * rpm * 2 * pi / 60,
         strain    = tool_wear * torque,
         fail      = factor(if_else(failure == 1, "Yes", "No"), levels = c("No", "Yes")))


# 4. Train/test split (80/20, stratified on failure) -----------------------------

set.seed(2026, sample.kind = "Rounding")
test_index <- createDataPartition(machines$fail, times = 1, p = 0.2, list = FALSE)
train_set  <- machines[-test_index, ]
test_set   <- machines[test_index, ]   # used only once, in section 9

split_summary <- tibble(
  Set      = c("Training (80%)", "Test (20%)"),
  Machines = c(nrow(train_set), nrow(test_set)),
  Failures = c(sum(train_set$failure), sum(test_set$failure)),
  Rate     = c(mean(train_set$failure), mean(test_set$failure))
)
print(split_summary)


# 5. Exploratory analysis (training set only) -----------------------------------

theme_set(theme_minimal(base_size = 11) +
            theme(plot.title = element_text(face = "bold"),
                  plot.title.position = "plot",
                  panel.grid.minor = element_blank()))
col_no  <- "#9AA5B1"
col_yes <- "#C0392B"

eda <- list()

eda$by_type <- train_set %>%
  group_by(type) %>%
  summarize(Machines = n(), Failures = sum(failure), Rate = mean(failure), .groups = "drop")

# Failure modes among the machines labelled as failures
eda$modes <- train_set %>%
  filter(failure == 1) %>%
  summarize(across(TWF:RNF, sum)) %>%
  pivot_longer(everything(), names_to = "Mode", values_to = "Count") %>%
  mutate(Description = recode(Mode,
                              TWF = "Tool wear failure",
                              HDF = "Heat dissipation failure",
                              PWF = "Power failure",
                              OSF = "Overstrain failure",
                              RNF = "Random failure")) %>%
  arrange(desc(Count))

eda$medians <- train_set %>%
  group_by(fail) %>%
  summarize(across(c(air_temp, process_temp, temp_diff, rpm, torque, power,
                     tool_wear, strain), median), .groups = "drop")

# Failure rate when power is outside the usual working range, and when the
# temperature difference is small
eda$power_range <- train_set %>%
  mutate(zone = case_when(power < 3500 ~ "Below 3,500 W",
                          power > 9000 ~ "Above 9,000 W",
                          TRUE ~ "3,500 to 9,000 W")) %>%
  group_by(zone) %>%
  summarize(Machines = n(), Rate = mean(failure), .groups = "drop")

eda$cor <- cor(select(train_set, air_temp, process_temp, temp_diff, rpm, torque,
                      power, tool_wear, strain, failure))

fig_type <- ggplot(eda$by_type, aes(type, Rate)) +
  geom_col(fill = col_yes, width = 0.6) +
  geom_text(aes(label = paste0(percent(Rate, 0.1), "\nn = ", comma(Machines))),
            vjust = -0.3, size = 3.3, lineheight = 0.9) +
  scale_y_continuous(labels = percent_format(1), expand = expansion(mult = c(0, 0.3))) +
  labs(title = "Failure rate by product quality type",
       x = "Type (L = low, M = medium, H = high quality)", y = "Failure rate")

fig_modes <- ggplot(eda$modes, aes(reorder(Description, Count), Count)) +
  geom_col(fill = col_yes, width = 0.6) +
  geom_text(aes(label = Count), hjust = -0.3, size = 3.3) +
  coord_flip() +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(title = "Failure modes of the failed machines (training set)",
       subtitle = "A machine can fail for more than one reason", x = NULL, y = "Machines")

fig_power <- ggplot(arrange(train_set, failure), aes(rpm, torque, colour = fail)) +
  geom_point(alpha = 0.6, size = 1) +
  geom_function(fun = function(x) 3500 / (x * 2 * pi / 60), colour = "grey30", linetype = "dashed") +
  geom_function(fun = function(x) 9000 / (x * 2 * pi / 60), colour = "grey30", linetype = "dashed") +
  scale_colour_manual(values = c(No = col_no, Yes = col_yes)) +
  coord_cartesian(ylim = range(train_set$torque)) +
  labs(title = "Rotational speed vs. torque",
       subtitle = "Dashed curves: constant power of 3,500 W and 9,000 W",
       x = "Rotational speed (rpm)", y = "Torque (Nm)", colour = "Failure")

fig_wear <- ggplot(arrange(train_set, failure), aes(tool_wear, torque, colour = fail)) +
  geom_point(alpha = 0.6, size = 1) +
  scale_colour_manual(values = c(No = col_no, Yes = col_yes)) +
  labs(title = "Tool wear vs. torque",
       subtitle = "Failures gather where both are high (overstrain)",
       x = "Tool wear (min)", y = "Torque (Nm)", colour = "Failure")

fig_temp <- ggplot(train_set, aes(temp_diff, fill = fail)) +
  geom_density(alpha = 0.6, colour = NA) +
  scale_fill_manual(values = c(No = col_no, Yes = col_yes)) +
  labs(title = "Process minus air temperature",
       x = "Temperature difference (K)", y = "Density", fill = "Failure")


# 6. Models, tuned with 5-fold cross-validation on the training set -------------

# Positive class: "Yes" (a failure). Metrics are computed on probabilities.
pr_auc  <- function(p, y) pr.curve(scores.class0 = p[y == "Yes"], scores.class1 = p[y == "No"])$auc.integral
roc_auc <- function(p, y) as.numeric(auc(roc(y, p, levels = c("No", "Yes"), direction = "<", quiet = TRUE)))

# One set of stratified folds, shared by every model
set.seed(2026, sample.kind = "Rounding")
folds <- createFolds(train_set$fail, k = 5)

# Fit-and-predict functions. Each takes training rows, new rows and settings,
# and returns the predicted probability of failure for the new rows.
f_logit_raw <- fail ~ type + air_temp + process_temp + rpm + torque + tool_wear
# Power failures happen when power is too low OR too high, so a squared term is added
f_logit_eng <- fail ~ type + air_temp + temp_diff + rpm + torque + tool_wear +
  power + I(power^2) + strain

fit_logit <- function(train, new, formula) {
  fit <- suppressWarnings(glm(formula, data = train, family = binomial))
  as.numeric(predict(fit, new, type = "response"))
}

rf_vars <- c("type", "air_temp", "process_temp", "temp_diff", "rpm", "torque",
             "power", "tool_wear", "strain")

fit_rf <- function(train, new, mtry, min_node, importance = "none") {
  fit <- ranger(x = train[rf_vars], y = train$fail, num.trees = 500, mtry = mtry,
                min.node.size = min_node, probability = TRUE, importance = importance,
                num.threads = 1, seed = 2026)
  list(prob = predict(fit, new[rf_vars])$predictions[, "Yes"], fit = fit)
}

# XGBoost needs a numeric matrix: the quality type is one-hot encoded
to_matrix <- function(df) model.matrix(~ type + air_temp + process_temp + temp_diff + rpm +
                                         torque + power + tool_wear + strain - 1, data = df)

fit_xgb <- function(train, new, max_depth, eta, nrounds) {
  dtrain <- xgb.DMatrix(to_matrix(train), label = as.numeric(train$fail == "Yes"))
  params <- list(objective = "binary:logistic", eta = eta, max_depth = max_depth,
                 subsample = 0.8, colsample_bytree = 0.8, min_child_weight = 1,
                 nthread = 1)
  set.seed(2026, sample.kind = "Rounding")
  fit <- xgb.train(params = params, data = dtrain, nrounds = nrounds, verbose = 0)
  list(prob = as.numeric(predict(fit, xgb.DMatrix(to_matrix(new)))), fit = fit)
}

# Out-of-fold predictions: every training machine gets one prediction from a
# model that did not see it
oof_predict <- function(fit_fun, ...) {
  prob <- numeric(nrow(train_set))
  for (k in seq_along(folds)) {
    held <- folds[[k]]
    out  <- fit_fun(train_set[-held, ], train_set[held, ], ...)
    prob[held] <- if (is.list(out)) out$prob else out
  }
  prob
}

# Logistic regressions have no settings to tune
oof <- list()
oof$logit_raw <- oof_predict(fit_logit, formula = f_logit_raw)
oof$logit_eng <- oof_predict(fit_logit, formula = f_logit_eng)

# Random forest: grid over mtry and minimum node size
rf_grid <- expand_grid(mtry = c(2, 3, 5), min_node = c(1, 5, 10))
rf_grid$cv_pr_auc <- pmap_dbl(rf_grid, function(mtry, min_node) {
  pr_auc(oof_predict(fit_rf, mtry = mtry, min_node = min_node), train_set$fail)
})
rf_best <- rf_grid %>% slice_max(cv_pr_auc, n = 1, with_ties = FALSE)
oof$rf  <- oof_predict(fit_rf, mtry = rf_best$mtry, min_node = rf_best$min_node)
print(rf_grid)

# XGBoost: grid over tree depth, learning rate and number of rounds
xgb_grid <- expand_grid(max_depth = c(3, 5), eta = c(0.05, 0.1), nrounds = c(200, 400))
xgb_grid$cv_pr_auc <- pmap_dbl(xgb_grid, function(max_depth, eta, nrounds) {
  pr_auc(oof_predict(fit_xgb, max_depth = max_depth, eta = eta, nrounds = nrounds),
         train_set$fail)
})
xgb_best <- xgb_grid %>% slice_max(cv_pr_auc, n = 1, with_ties = FALSE)
oof$xgb  <- oof_predict(fit_xgb, max_depth = xgb_best$max_depth, eta = xgb_best$eta,
                        nrounds = xgb_best$nrounds)
print(xgb_grid)

model_labels <- c(logit_raw = "Logistic regression (raw measurements)",
                  logit_eng = "Logistic regression (+ physical features)",
                  rf        = "Random forest",
                  xgb       = "XGBoost")

cv_summary <- imap_dfr(oof, function(p, m) {
  tibble(model = m, Model = model_labels[[m]],
         `CV PR-AUC` = pr_auc(p, train_set$fail),
         `CV ROC-AUC` = roc_auc(p, train_set$fail))
})
print(cv_summary)

# The final model is the one with the best cross-validated PR-AUC
winner <- cv_summary$model[which.max(cv_summary$`CV PR-AUC`)]
cat("Selected model:", model_labels[[winner]], "\n")


# 7. Decision threshold, chosen on out-of-fold predictions ----------------------

# A missed failure (unplanned breakdown) is assumed to cost 10 times more than a
# false alarm (an unneeded inspection). The threshold minimizes the total cost.
cost_fn <- 10
cost_fp <- 1

confusion <- function(p, y, t) {
  pred <- p >= t
  c(tp = sum(pred & y == "Yes"), fp = sum(pred & y == "No"),
    fn = sum(!pred & y == "Yes"), tn = sum(!pred & y == "No"))
}

thresholds <- seq(0.01, 0.99, by = 0.01)
threshold_curve <- map_dfr(thresholds, function(t) {
  cc <- confusion(oof[[winner]], train_set$fail, t)
  tibble(Threshold = t,
         Cost      = cost_fn * cc[["fn"]] + cost_fp * cc[["fp"]],
         Precision = if ((cc[["tp"]] + cc[["fp"]]) > 0) cc[["tp"]] / (cc[["tp"]] + cc[["fp"]]) else NA_real_,
         Recall    = cc[["tp"]] / (cc[["tp"]] + cc[["fn"]]))
})
best_threshold <- threshold_curve$Threshold[which.min(threshold_curve$Cost)]
cat("Cost-optimal threshold (10:1):", best_threshold, "\n")

fig_threshold <- threshold_curve %>%
  ggplot(aes(Threshold, Cost)) +
  geom_line(colour = "#2C7FB8", linewidth = 0.8) +
  geom_vline(xintercept = best_threshold, linetype = "dashed", colour = col_yes) +
  geom_vline(xintercept = 0.5, linetype = "dotted", colour = "grey40") +
  labs(title = "Total cost by decision threshold (cross-validation)",
       subtitle = sprintf("Cost = 10 x missed failures + 1 x false alarms. Red: chosen threshold (%.2f); dotted: 0.50",
                          best_threshold),
       x = "Probability threshold", y = "Total cost on the training folds")


# 8. Refit every model on the full training set ---------------------------------

test_prob <- list()
test_prob$logit_raw <- fit_logit(train_set, test_set, f_logit_raw)
test_prob$logit_eng <- fit_logit(train_set, test_set, f_logit_eng)
rf_final  <- fit_rf(train_set, test_set, rf_best$mtry, rf_best$min_node, importance = "permutation")
test_prob$rf <- rf_final$prob
xgb_final <- fit_xgb(train_set, test_set, xgb_best$max_depth, xgb_best$eta, xgb_best$nrounds)
test_prob$xgb <- xgb_final$prob

importance_tbl <- if (winner == "xgb") {
  xgb.importance(model = xgb_final$fit) %>%
    as_tibble() %>% transmute(Variable = Feature, Importance = 100 * Gain / max(Gain))
} else {
  enframe(rf_final$fit$variable.importance, name = "Variable", value = "Importance") %>%
    mutate(Importance = 100 * Importance / max(Importance))
}
importance_tbl <- arrange(importance_tbl, desc(Importance))
importance_method <- if (winner == "xgb") "gain" else "permutation importance"

fig_importance <- ggplot(importance_tbl, aes(Importance, reorder(Variable, Importance))) +
  geom_col(fill = "#2C7FB8", width = 0.7) +
  geom_text(aes(label = sprintf("%.0f", Importance)), hjust = -0.2, size = 3.2) +
  scale_x_continuous(limits = c(0, 110)) +
  labs(title = paste("Variable importance:", model_labels[[winner]]),
       x = paste0("Relative importance (", importance_method, ", top = 100)"), y = NULL)


# 9. Final evaluation on the test set (used once) -------------------------------

test_auc <- imap_dfr(test_prob, function(p, m) {
  tibble(model = m, Model = model_labels[[m]],
         `PR-AUC` = pr_auc(p, test_set$fail), `ROC-AUC` = roc_auc(p, test_set$fail))
})
print(test_auc)

metrics_at <- function(p, y, t) {
  cc <- confusion(p, y, t)
  tibble(Threshold = t,
         Precision = cc[["tp"]] / max(1, cc[["tp"]] + cc[["fp"]]),
         Recall    = cc[["tp"]] / (cc[["tp"]] + cc[["fn"]]),
         F1        = 2 * cc[["tp"]] / (2 * cc[["tp"]] + cc[["fp"]] + cc[["fn"]]),
         `Missed failures` = cc[["fn"]], `False alarms` = cc[["fp"]],
         Cost      = cost_fn * cc[["fn"]] + cost_fp * cc[["fp"]])
}

winner_prob <- test_prob[[winner]]
n_fail_test <- sum(test_set$fail == "Yes")
n_ok_test   <- sum(test_set$fail == "No")

decision_table <- bind_rows(
  tibble(Rule = "Never inspect", Threshold = NA, Precision = NA, Recall = 0, F1 = 0,
         `Missed failures` = n_fail_test, `False alarms` = 0, Cost = cost_fn * n_fail_test),
  tibble(Rule = "Inspect every machine", Threshold = NA, Precision = n_fail_test / nrow(test_set),
         Recall = 1, F1 = 2 * n_fail_test / (2 * n_fail_test + n_ok_test),
         `Missed failures` = 0, `False alarms` = n_ok_test, Cost = cost_fp * n_ok_test),
  metrics_at(winner_prob, test_set$fail, 0.5) %>% mutate(Rule = "Model, threshold 0.50"),
  metrics_at(winner_prob, test_set$fail, best_threshold) %>% mutate(Rule = "Model, cost-optimal threshold")
) %>% relocate(Rule)
print(decision_table)

# Which failure modes does the final model catch at the chosen threshold?
caught <- winner_prob >= best_threshold
mode_recall <- map_dfr(c("TWF", "HDF", "PWF", "OSF", "RNF"), function(m) {
  rows <- test_set[[m]] == 1 & test_set$failure == 1
  tibble(Mode = m, Failures = sum(rows), Caught = sum(caught[rows]))
}) %>%
  mutate(Description = recode(Mode, TWF = "Tool wear failure", HDF = "Heat dissipation failure",
                              PWF = "Power failure", OSF = "Overstrain failure",
                              RNF = "Random failure"),
         Recall = if_else(Failures > 0, Caught / Failures, NA_real_)) %>%
  relocate(Description, .after = Mode)
print(mode_recall)

# Uncertainty: 1,000 bootstrap resamples of the test set
set.seed(2026, sample.kind = "Rounding")
boot <- replicate(1000, {
  i <- sample(nrow(test_set), replace = TRUE)
  y <- test_set$fail[i]; p <- winner_prob[i]
  c(pr_auc = pr_auc(p, y), recall = mean(p[y == "Yes"] >= best_threshold))
})
boot_ci <- apply(boot, 1, quantile, probs = c(0.025, 0.975))
print(boot_ci)

pr_curves <- imap_dfr(test_prob, function(p, m) {
  pr <- pr.curve(scores.class0 = p[test_set$fail == "Yes"],
                 scores.class1 = p[test_set$fail == "No"], curve = TRUE)
  tibble(Model = sprintf("%s (%.3f)", model_labels[[m]], pr_auc(p, test_set$fail)),
         Recall = pr$curve[, 1], Precision = pr$curve[, 2])
})

fig_pr <- ggplot(pr_curves, aes(Recall, Precision, colour = Model)) +
  geom_hline(yintercept = mean(test_set$failure), linetype = "dashed", colour = "grey60") +
  geom_path(linewidth = 0.8) +
  scale_colour_brewer(palette = "Set1") +
  labs(title = "Precision-recall curves on the test set",
       subtitle = "Legend: PR-AUC. Dashed line: a random model (the failure rate)",
       colour = NULL) +
  theme(legend.position = "bottom", legend.direction = "vertical")

cat(sprintf("\nFINAL MODEL: %s | test PR-AUC %.3f | recall %.1f%% at threshold %.2f\n",
            model_labels[[winner]], test_auc$`PR-AUC`[test_auc$model == winner],
            100 * decision_table$Recall[4], best_threshold))


# 10. Save figures and results --------------------------------------------------

figures <- list(type = fig_type, modes = fig_modes, power = fig_power, wear = fig_wear,
                temp = fig_temp, threshold = fig_threshold, importance = fig_importance,
                pr = fig_pr)
ggsave("figures/fig1_failure_modes.png", fig_modes, width = 7, height = 3.6, dpi = 150, bg = "white")
ggsave("figures/fig2_speed_torque.png", fig_power, width = 7, height = 4.5, dpi = 150, bg = "white")
ggsave("figures/fig3_wear_torque.png", fig_wear, width = 7, height = 4.5, dpi = 150, bg = "white")
ggsave("figures/fig4_pr_curves.png", fig_pr, width = 7, height = 5.5, dpi = 150, bg = "white")
ggsave("figures/fig5_cost_threshold.png", fig_threshold, width = 7, height = 4, dpi = 150, bg = "white")
ggsave("figures/fig6_importance.png", fig_importance, width = 7, height = 4, dpi = 150, bg = "white")

saveRDS(list(
  checks = checks, split = split_summary, eda = eda, figures = figures,
  rf_grid = rf_grid, rf_best = rf_best, xgb_grid = xgb_grid, xgb_best = xgb_best,
  cv = cv_summary, winner = winner, labels = model_labels,
  cost = c(fn = cost_fn, fp = cost_fp), threshold = best_threshold,
  threshold_curve = threshold_curve, test_auc = test_auc, decisions = decision_table,
  mode_recall = mode_recall, boot_ci = boot_ci, importance = importance_tbl,
  importance_method = importance_method,
  run_date = Sys.Date(), r_version = R.version.string,
  versions = map_chr(set_names(packages), ~ as.character(packageVersion(.x)))
), "results/report_results.rds")
cat("Saved results/report_results.rds and figures/\n")
