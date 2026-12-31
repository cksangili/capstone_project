# Customer Churn Prediction — Sprint 2: Exploratory Data Analysis (EDA)

## Submission overview
This folder contains the Sprint 2 deliverables requested by the project brief:

- `README.md` — EDA findings, insights, and implications for classification modeling.
- `eda.ipynb` — comprehensive EDA notebook with profiling, data-quality checks, distributions, outlier screening, relationships to churn, and visualizations.
- `requirements.txt` — Python dependencies for analysis and visualization.

`synthetic_data_324.csv` is included as a supporting input file because the notebook loads it by relative filename. It is not listed as one of the three documentation deliverables, but is needed to reproduce the notebook unless the evaluation environment supplies the data separately.

## Objective
Explore the dataset to understand its structure, identify data quality concerns, examine feature distributions and churn-related patterns, and inform preprocessing and feature engineering for a binary classification solution.

## Dataset profile
- 1,000 rows and 7 columns
- 6 predictors and 1 target (`customer_churn`)
- Target labels: `Churned`, `Not Churned`
- Synthetic educational dataset
- Missing cells found: 0
- Exact duplicate rows found: 0
- Duplicate predictor-only rows: inspect the notebook's check

### Target balance
| Label | Count | Percentage |
|---|---:|---:|
| Not Churned | 850 | 85.0% |
| Churned | 150 | 15.0% |

The target is imbalanced. A classifier that always predicts `Not Churned` would achieve 85% accuracy while detecting no churners. Accuracy alone is therefore not an adequate model-selection measure; later sprints should include churn precision, recall, F1, Average Precision / PR-AUC, ROC-AUC, and confusion matrix.

### Membership tier distribution
| Tier | Count | Percentage |
|---|---:|---:|
| Basic | 500 | 50.0% |
| Premium | 300 | 30.0% |
| VIP | 200 | 20.0% |

## Numeric feature summary
| Feature | Mean | Median | Std. dev. | Min | Max |
|---|---:|---:|---:|---:|---:|
| `monthly_spend` | 122.196 | 110.085 | 55.204 | 36.460 | 517.600 |
| `number_of_store_visits_per_month` | 2.013 | 1.650 | 1.464 | 0.054 | 11.210 |
| `customer_satisfaction_score` | 4.198 | 4.350 | 0.650 | 1.550 | 5.000 |
| `number_of_complaints` | 1.840 | 1.330 | 1.788 | 0.002 | 12.360 |
| `discount_usage_rate` | 0.281 | 0.262 | 0.157 | 0.003 | 0.842 |

## Initial churn-group patterns
Group means in the dataset show the following descriptive differences:
- Churned customers have higher mean monthly spend (155.581) than non-churned customers (116.305).
- Churned customers have slightly fewer mean store visits (1.985 vs. 2.018).
- Churned customers have higher mean satisfaction score (4.654 vs. 4.118).
- Churned customers have fewer mean complaints (0.934 vs. 2.000).
- Discount usage rates are similar (0.291 vs. 0.279).

Membership-tier churn proportions are 19.2% for Basic, 13.3% for Premium, and 7.0% for VIP. These are observations in this synthetic dataset only. Some patterns may seem counterintuitive; do not infer causation or assume they represent real customers. Confirm target-generation logic and feature definitions before interpreting them for business decisions.

## EDA notebook coverage
The notebook includes:
1. Dataset loading, preview, schema and numeric/categorical profiling
2. Missing-value, exact duplicate, predictor duplicate, category-label, and domain-range checks
3. Target distribution and majority-class baseline
4. Numeric descriptive statistics, histograms, KDE plots, and boxplots
5. Membership-tier counts and categorical churn cross-tabs
6. IQR-based outlier screening (flags observations; does not automatically delete them)
7. Numeric features compared by churn class using summary statistics and boxplots/violin plots
8. Pearson correlation heatmap and pairwise numeric plots
9. EDA summary and modeling recommendations
10. Optional export of reusable EDA tables to CSV

## Modeling implications
- Use stratified train/test splitting and stratified cross-validation to preserve minority-class proportions.
- Keep the target out of predictors and explicitly encode `Churned` as the positive class.
- One-hot encode `membership_tier`.
- Fit imputation, encoding, scaling, and any outlier treatment inside a training-only pipeline to prevent leakage.
- Consider scaling numeric features for Logistic Regression and distance-based algorithms; tree models typically do not require scaling.
- Inspect skew and outlier flags; treat them as investigation prompts, not automatic deletion rules.
- Report multiple metrics, especially churn recall/precision, F1 and Average Precision / PR-AUC, alongside ROC-AUC and confusion matrix.

## Run instructions
Run from this folder so the relative dataset path works:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Open `eda.ipynb` and run all cells. The notebook uses standard Python data-analysis and visualization packages. It exports optional summary CSV files into the working folder.

## Limitations
- Dataset is synthetic and may not represent real churn behavior.
- No customer ID, tenure, transaction timestamps, contract details, or retention campaign outcomes are provided.
- EDA associations are descriptive and do not establish causality.
- Feature units and definitions should be verified with a data owner before production use.
- Outlier flags are not proof of invalid data.

## Conclusion
The data contains 1,000 complete records with a 15% churn class and no exact duplicate rows. It is suitable for demonstrating an EDA workflow, but its synthetic nature and unusual observed churn-group patterns require caution. The notebook supplies reproducible data-quality checks, plots, feature-by-target summaries, and recommendations for leakage-safe classification modeling.
