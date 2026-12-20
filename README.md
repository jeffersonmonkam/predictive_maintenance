# ⚙️ Predictive Maintenance: Predicting Machine Failures in R

[![HarvardX](https://img.shields.io/badge/HarvardX-PH125.9x%20Data%20Science%20Capstone-A51C30?style=flat&logo=edx&logoColor=white)](https://www.edx.org/certificates/professional-certificate/harvardx-data-science)
![R](https://img.shields.io/badge/R-4.3.3-276DC3?style=flat&logo=r&logoColor=white)
![Tidyverse](https://img.shields.io/badge/Tidyverse-2.0.0-1A162D?style=flat&logo=tidyverse&logoColor=white)
![ranger](https://img.shields.io/badge/ranger-0.16.0-2E7D32?style=flat)
![xgboost](https://img.shields.io/badge/xgboost-3.2.1-0f62fe?style=flat)
![caret](https://img.shields.io/badge/caret-6.0.94-013243?style=flat)
![Dataset](https://img.shields.io/badge/Dataset-AI4I_2020_(UCI)-ff69b4?style=flat)
![R Markdown](https://img.shields.io/badge/Report-R_Markdown_%2F_LaTeX-008080?style=flat&logo=latex&logoColor=white)
[![R code check](https://github.com/jeffersonmonkam/predictive-maintenance-ai4i/actions/workflows/check.yml/badge.svg)](https://github.com/jeffersonmonkam/predictive-maintenance-ai4i/actions/workflows/check.yml)
![Test PR-AUC](https://img.shields.io/badge/Test_PR--AUC-0.907-brightgreen?style=flat)
![Recall](https://img.shields.io/badge/Failures_detected-80.9%25-success?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

An unplanned machine breakdown stops production and usually costs far more than an inspection.
This project predicts **machine failures from process measurements** (temperatures, rotational
speed, torque and tool wear) and turns the prediction into a **maintenance decision**: inspect the
machine or not.

It uses the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
from the UCI Machine Learning Repository: 10,000 records of a milling machine, of which only 339
(3.4%) are failures. It was built as the **Choose Your Own** project of the
**HarvardX PH125.9x Data Science Capstone**.

**Result.** The final random forest reaches a **test PR-AUC of 0.907** (a random model scores 0.034)
and, at a threshold chosen to minimize maintenance cost, **detects 80.9% of the failures with no
false alarm**, cutting the cost of failures by a factor of about 5 compared with doing nothing.

---

## 📸 Key Figures

All figures are produced by `predictive_maintenance.R`. The exploration uses the training set only.

### 1. Why machines fail
*Heat dissipation, overstrain and power failures dominate. A machine can fail for several reasons at once.*

![Failure modes](figures/fig1_failure_modes.png)

### 2. Speed, torque and power
*Every machine running above 9,000 W or below 3,500 W failed, against 2.5% in between: the risk is not linear.*

![Speed vs torque](figures/fig2_speed_torque.png)

### 3. Tool wear and torque
*Failures gather where both are high, which is why their product (strain) is a strong feature.*

![Tool wear vs torque](figures/fig3_wear_torque.png)

### 4. Model comparison
*Tree models clearly beat logistic regression on precision-recall.*

![Precision-recall curves](figures/fig4_pr_curves.png)

### 5. Choosing the decision threshold
*A missed failure is assumed to cost 10 times a false alarm. The cost curve is flat around the optimum.*

![Cost by threshold](figures/fig5_cost_threshold.png)

### 6. What the model relies on
*The three physical features (strain, power and temperature difference) are among the most important variables.*

![Variable importance](figures/fig6_importance.png)

---

## 📊 Results

### Model comparison

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC |
| :--- | :---: | :---: | :---: |
| Logistic regression (raw measurements) | `0.480` | `0.358` | `0.879` |
| Logistic regression (+ physical features) | `0.533` | `0.468` | `0.918` |
| **Random forest** (mtry = 5, min node size = 5) | **`0.905`** | **`0.907`** | `0.975` |
| XGBoost (depth = 5, eta = 0.05, 200 trees) | `0.882` | `0.872` | `0.974` |

The random forest was selected on cross-validated PR-AUC, before the test set was used.
A bootstrap of the test set gives a 95% interval of 0.845 to 0.961 for its PR-AUC.

### Maintenance decisions on the test set (2,001 machines, 68 failures)

| Rule | Failures detected | Missed failures | False alarms | Cost (10 × missed + false alarms) |
| :--- | :---: | :---: | :---: | :---: |
| Never inspect | 0% | 68 | 0 | 680 |
| Inspect every machine | 100% | 0 | 1,933 | 1,933 |
| **Model, cost-optimal threshold (0.40)** | **80.9%** | **13** | **0** | **130** |

### Which failures are detected?

| Failure mode | Failures in test set | Detected |
| :--- | :---: | :---: |
| Heat dissipation | 26 | 26 (100%) |
| Power | 20 | 20 (100%) |
| Overstrain | 15 | 15 (100%) |
| Tool wear | 11 | 0 (0%) |

Tool wear failures happen at a random moment once wear reaches 200 to 240 minutes, so they cannot be
predicted from a single reading. A fixed tool replacement rule is a better answer for them.

---

## 🏗️ Pipeline

```mermaid
flowchart LR
    A[AI4I 2020 data<br/>10,000 records] --> B[Remove IDs and<br/>failure-mode flags]
    B --> C[Physical features<br/>temp_diff, power, strain]
    C --> D[Stratified split]
    D --> E[Training set 80%]
    D --> F[Test set 20%]
    E --> G[5-fold CV<br/>4 models, tuning grids]
    G --> H[Best model on PR-AUC]
    H --> I[Cost-optimal threshold<br/>on out-of-fold predictions]
    I --> J[Refit on training set]
    J --> K[Evaluate once on test set]
    F --> K
```

## ✨ Key Features

* **No data leakage.** The failure-mode flags (TWF, HDF, PWF, OSF, RNF) reveal the answer, so they
  are never given to the models; they are used only to explore the data and analyse the errors.
  The test set is used once, at the end.
* **Domain knowledge.** Three features come from basic mechanics: temperature difference,
  mechanical power (torque × angular speed) and strain (tool wear × torque).
* **Fair comparison.** All models share the same 5 stratified folds; the final model is chosen on
  cross-validated PR-AUC, which suits rare events better than accuracy or ROC-AUC.
* **Business decision.** The decision threshold minimizes a maintenance cost, not an abstract score.
* **Honest uncertainty.** Bootstrap intervals are reported for the test PR-AUC and recall.
* **Report always matches the code.** Every number in the PDF is computed from the saved results.
* **Automatic check.** A GitHub Actions workflow checks on every push that the required files exist
  and that the R script and the report code are valid R.

## 🧰 Tech Stack

| Category | Tool | Version used |
| :--- | :--- | :---: |
| Language | R | 4.3.3 |
| Data handling and plots | tidyverse (dplyr, ggplot2, readr, purrr) | 2.0.0 |
| Data splitting | caret | 6.0.94 |
| Random forest | ranger | 0.16.0 |
| Gradient boosting | xgboost | 3.2.1.1 |
| ROC and PR curves | pROC, PRROC | 1.18.5, 1.4 |
| Report | rmarkdown, knitr, kableExtra, LaTeX | — |
| Automation | GitHub Actions | — |

## 📂 Repository Structure

```
.
├── .github/
│   └── workflows/
│       └── check.yml                       # Checks files and R code on every push
├── figures/                                # Figures used in this README (made by the script)
│   ├── fig1_failure_modes.png
│   ├── fig2_speed_torque.png
│   ├── fig3_wear_torque.png
│   ├── fig4_pr_curves.png
│   ├── fig5_cost_threshold.png
│   └── fig6_importance.png
├── .gitignore                              # Excludes the downloaded data and result cache
├── LICENSE                                 # MIT License
├── README.md
├── predictive-maintenance-ai4i.Rproj       # RStudio project
├── predictive_maintenance.R                # Full pipeline: data, exploration, models, evaluation
├── predictive_maintenance_report.Rmd       # Report source
└── predictive_maintenance_report.pdf       # Report (PDF)
```

## 💻 Run It Yourself

1. **Clone the repository**
   ```bash
   git clone https://github.com/jeffersonmonkam/predictive-maintenance-ai4i.git
   cd predictive-maintenance-ai4i
   ```
2. **Open the project** by double-clicking `predictive-maintenance-ai4i.Rproj` in RStudio.
3. **Run the pipeline.** Packages and data are installed and downloaded automatically (about 1 minute).
   ```r
   source("predictive_maintenance.R")
   ```
4. **Build the report** (needs LaTeX, for example `tinytex::install_tinytex()`):
   ```r
   rmarkdown::render("predictive_maintenance_report.Rmd")
   ```

## ⚠️ Limitations

The data are **synthetic**: they imitate a real machine, but real sensor data are noisier and the
thresholds seen here would not be so sharp. Each record is a single reading, so the history of a
machine is not used. The 10-to-1 cost ratio is an assumption that a real plant should replace with
its own costs.

## 📄 License

MIT, see [LICENSE](LICENSE). Dataset: Matzka, S. (2020), *Explainable Artificial Intelligence for
Predictive Maintenance Applications*, AI4I 2020; UCI Machine Learning Repository.

## 👤 Author

**Jefferson Monkam Tchayo**

GitHub: [@jeffersonmonkam](https://github.com/jeffersonmonkam)

Completed as the Choose Your Own project of the HarvardX Professional Certificate in Data Science (PH125.9x).
