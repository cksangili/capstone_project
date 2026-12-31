# Customer Churn Prediction — Sprint 1 Literature Review

## 1. Project overview

**Problem type:** Supervised binary classification  
**Business objective:** Identify customers who may leave (churn) early enough to support targeted retention activity.  
**Target column:** `customer_churn` (`Churned` / `Not Churned`)  
**Dataset:** `synthetic_data_324.csv` (1,000 records, 7 columns)

This review informs the initial modelling approach. The supplied dataset is synthetic and contains a small set of customer behavior and satisfaction variables. Literature from telecom, retail banking, and general classification practice is relevant, but results reported on those domains cannot be assumed to transfer directly to this dataset.

## 2. Dataset understanding and initial observations

| Attribute | Meaning / handling |
|---|---|
| `monthly_spend` | Numeric customer spend; retain as numeric and inspect skew/outliers |
| `number_of_store_visits_per_month` | Numeric behavioral frequency; retain numeric |
| `customer_satisfaction_score` | Numeric satisfaction rating; validate scale and distribution |
| `number_of_complaints` | Numeric count-like feature; inspect extreme values and possible skew |
| `membership_tier` | Categorical Basic/Premium/VIP; one-hot encode for most baseline models |
| `discount_usage_rate` | Numeric rate; inspect whether values lie in the expected 0–1 range |
| `customer_churn` | Binary label; map Churned to positive class (1) |

Initial inspection of the provided CSV:
- 1,000 rows and 7 columns (6 predictors + target).
- No missing values were found in the initial scan.
- Target distribution: 150 Churned (15%) and 850 Not Churned (85%); class imbalance is present.
- Membership tier counts: Basic 500, Premium 300, VIP 200.
- The file is synthetic. The notebook should be treated as a reproducible learning baseline, not a validated production churn system.
- Check for duplicates, impossible values, leakage, and whether synthetic label-generation rules create unusually easy or artificial patterns before interpreting model performance.

## 3. Literature review

### 3.1 Churn prediction as a classification and business decision problem

Churn prediction is usually framed as estimating the probability that a customer will leave within a defined future period. This requires a clear operational churn definition, prediction horizon, and point-in-time feature availability. A model is useful when its scores support an action (such as a retention offer), not simply when it produces a high accuracy score.

A cost-sensitive churn modelling study argues that conventional statistical metrics can select a model that is not optimal for retention campaigns, because the costs and benefits of different errors and interventions vary. Therefore, future work should combine predictive quality with campaign economics: contact cost, offer cost, expected customer value, and the probability that an intervention changes behavior. [Verbeke et al., 2012](https://doi.org/10.1016/j.ejor.2011.09.031); [A novel cost-sensitive framework, 2015](https://link.springer.com/article/10.1186/s40165-015-0014-6).

A 2024 survey of churn-prediction techniques reports a range of algorithms, datasets, and evaluation metrics, and highlights data quality, class imbalance, and practical evaluation as recurring issues. Although the survey is telecom-focused, these challenges are broadly relevant to churn classification. [Barsotti et al., 2024](https://link.springer.com/article/10.1007/s42979-024-02722-7).

### 3.2 Candidate model architectures

**Logistic Regression — interpretable baseline**
- Models churn probability through a linear relationship in log-odds space.
- Fast, reproducible, and provides a useful benchmark.
- Numeric scaling is generally useful; categorical predictors require encoding.
- May underfit nonlinear interactions unless engineered features are added.

**Decision Tree / Random Forest — nonlinear, interaction-capable models**
- Trees learn rule-based splits and can capture nonlinear effects and interactions with limited manual feature construction.
- Random Forest averages many trees to reduce variance and is usually robust to scaling.
- Interpretability is lower than a single tree or linear model; feature importance can be biased or misleading when predictors are correlated.

**Gradient-Boosted Trees (e.g., XGBoost / LightGBM / CatBoost)**
- Sequentially builds trees to improve errors from earlier learners and is often strong on structured tabular data.
- Can model nonlinear patterns and interactions; supports regularization and class weighting in many implementations.
- Requires tuning and careful validation to avoid overfitting.
- This capstone's initial notebook uses scikit-learn's HistGradientBoostingClassifier or GradientBoosting alternatives where compatible, keeping dependencies modest.

**Support Vector Machine and k-Nearest Neighbors**
- Can be useful comparative models, especially on small datasets.
- SVM often requires scaling and careful kernel/parameter selection; probability estimates may require calibration.
- KNN is sensitive to scaling, irrelevant features, and dimensionality, and inference can be costly on larger datasets.

**Neural networks**
- Can learn complex representations but usually need more data, tuning, and operational effort than simple tabular baselines.
- With only 1,000 rows and six predictors, a neural network is not the first recommended model; it can be considered later if data volume and complexity increase.

**Recommended Sprint 1 shortlist:** Logistic Regression, Random Forest, and Gradient Boosting. Start with transparent baselines and compare them using identical split and metric conventions. A recent end-to-end churn framework also compares Logistic Regression, Random Forest, XGBoost, and MLP alongside preprocessing and explainability. [2026 framework paper](https://www.tandfonline.com/doi/abs/10.1080/29966892.2026.2701487).

### 3.3 Preprocessing and data leakage prevention

Recommended practices:
1. Inspect schema, label values, missingness, duplicates, ranges, distributions, and class proportions.
2. Split into train and test sets before learning preprocessing parameters. Use a stratified split for a classification target.
3. Fit imputers, scalers, encoders, feature selection, and resampling only on training folds.
4. Put transformations and estimators inside a scikit-learn `Pipeline` / `ColumnTransformer`; this reduces leakage risk during cross-validation and tuning.
5. Keep the final test set untouched until model selection and threshold choices are complete.
6. For future customer datasets, use time-based splits if deployment predicts future churn from earlier snapshots; random splits can overstate performance when time or customer identity leaks across partitions.

Scikit-learn explicitly warns that fitting preprocessing on the full dataset can leak test information and create overly optimistic scores; pipelines help ensure transformations are learned only from training data. [Scikit-learn: Common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html); [Cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html).

### 3.4 Feature engineering

Churn research commonly uses customer activity, tenure/recency, frequency, monetary value, service usage, satisfaction, and interaction history. A banking churn framework illustrates RFM-style (recency, frequency, monetary) feature engineering and evaluates boosted trees and elastic-net methods on large transactional data. [Retail banking churn framework, 2023](https://link.springer.com/article/10.1186/s40854-023-00558-3).

For the supplied dataset, possible feature work is limited by available columns:
- Spend per visit, if visits are nonzero and the business meaning is appropriate.
- Complaint rate or complaint burden, while avoiding duplicate information and unstable ratios.
- Satisfaction × complaints or satisfaction × visits interaction terms, tested only within training folds.
- Membership tier encoded as one-hot categories; avoid imposing an arbitrary Basic < Premium < VIP numeric order unless the ordering is justified.
- Investigate outliers and skew in spend and complaints. Robust scaling or log transforms may help linear models, but must be validated and should preserve interpretability.
- Confirm that features are measured before the churn outcome. Post-churn activity or label-derived variables would be leakage.

Do not add engineered features simply to increase feature count. Use domain reasoning, cross-validation, and ablation to determine whether they improve generalization.

### 3.5 Class imbalance

With a 15% churn rate in the supplied dataset, a classifier predicting every customer as “Not Churned” would achieve 85% accuracy but detect no churners. This demonstrates why accuracy alone is insufficient.

Potential strategies:
- Use stratified train/test splitting and stratified cross-validation.
- Establish a baseline with no resampling.
- Try `class_weight="balanced"` for compatible models.
- If resampling (e.g., random oversampling or SMOTE) is tested, apply it **inside training folds only**; never resample before the split.
- Compare recall/precision and PR-AUC; report class-level metrics.
- Treat the 0.5 decision threshold as a default, not a business optimum. Select a threshold on validation data based on retention capacity, error costs, or desired recall, then evaluate once on the held-out test set.

Churn literature documents imbalance and stresses metrics focused on the churn class; precision-recall analysis is especially useful when the positive class is uncommon. [Churn labelling and evaluation study](https://journals.sagepub.com/doi/full/10.15388/22-INFOR484); [Scikit-learn precision-recall guide](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html).

### 3.6 Evaluation metrics

Use a metric set rather than one score:

| Metric | What it measures | Churn use / caveat |
|---|---|---|
| Accuracy | Fraction correct overall | Easy to explain, but misleading under imbalance |
| Precision | Of predicted churners, fraction actually churned | Helps control wasted retention outreach |
| Recall / Sensitivity | Of actual churners, fraction identified | Important when missing churners is costly |
| F1-score | Harmonic mean of precision and recall | Useful single score when both matter; depends on threshold |
| ROC-AUC | Ranking ability across thresholds | Common and threshold-independent; can look optimistic with severe imbalance |
| PR-AUC / Average Precision | Precision-recall tradeoff across thresholds | More informative for minority positive class; compare to churn prevalence baseline |
| Specificity | Fraction of non-churners correctly identified | Complements recall and helps understand false-positive burden |
| Confusion matrix | Counts of TP, FP, TN, FN | Converts metrics into operational volumes |
| Brier score / calibration curve | Probability accuracy/calibration | Useful if decisions depend on risk probabilities |
| Business profit / expected cost | Campaign value under costs and benefits | Best eventual business metric when costs, offer response, and customer value are available |

Precision and recall definitions and their threshold tradeoff are documented by scikit-learn. Cost-sensitive churn literature warns that equal-weight statistical errors may not reflect campaign economics. [Scikit-learn precision-recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html); [Cost-sensitive churn study](https://link.springer.com/article/10.1186/s40165-015-0014-6).

**Primary Sprint 1 reporting recommendation:** PR-AUC / Average Precision, churn-class recall, precision, F1, ROC-AUC, accuracy, and confusion matrix. Select a final threshold only after defining the retention team's acceptable false-positive volume and the cost of missed churners.

### 3.7 Model explainability and deployment considerations

- Begin with logistic regression coefficients (after documenting encoding/scaling) and tree-based feature importance as exploratory aids.
- Prefer permutation importance on held-out data or SHAP in a later iteration; correlated features can distribute or distort importance.
- Check calibration if probability values are used for customer prioritization.
- Report subgroup performance (e.g., membership tier) to detect uneven model behavior, subject to adequate sample sizes and privacy/business review.
- Operational deployment requires a defined churn window, refresh schedule, monitoring for drift, reproducible preprocessing, and a retention action strategy.
- Synthetic data does not validate real-world causal effects. A churn risk score does not prove that a discount or outreach will prevent churn.

## 4. Proposed methodology

1. **Problem definition:** Predict `Churned` vs `Not Churned`; define churn as positive class.
2. **Data audit:** Verify schema, missing values, duplicates, ranges, label balance, and synthetic-data limitations.
3. **Split:** Stratified 80/20 holdout; fixed random seed for reproducibility.
4. **Preprocess:** Numeric imputation + scaling for Logistic Regression; categorical imputation + one-hot encoding; tree models use the same categorical encoding and generally do not need scaling.
5. **Baseline:** DummyClassifier (most frequent) to expose the accuracy trap.
6. **Candidate models:** Logistic Regression, Random Forest, Gradient Boosting.
7. **Validation:** Stratified 5-fold cross-validation on training data, using Average Precision as the main ranking metric; compare recall, F1, and ROC-AUC as supporting metrics.
8. **Selection/tuning:** Tune limited hyperparameters on training folds only; use class weights where justified.
9. **Final evaluation:** Evaluate the chosen model once on the holdout test set; show confusion matrix, classification report, ROC and precision-recall curves.
10. **Threshold and business framing:** Present 0.5 results and a validation-based threshold alternative; do not claim an optimized business threshold without retention-cost inputs.
11. **Explainability:** Report model feature importance / coefficients with limitations.
12. **Reproducibility:** Record random seed, package versions, data source, and selected model.

## 5. Risks and limitations

- Dataset is small (1,000 rows), synthetic, and lacks customer IDs, tenure, contract details, time series, and actual retention campaign outcomes.
- 15% churn class may produce noisy estimates; cross-validation and confidence-aware interpretation are important.
- A random split may not represent future customer behavior.
- Model performance on synthetic data may not transfer to real customers.
- Without intervention outcomes and cost data, the project predicts churn risk but cannot optimize retention profit or establish causal treatment effects.

## 6. Conclusion

The recommended approach is a leakage-safe, reproducible classification pipeline with a Dummy baseline and interpretable Logistic Regression followed by tree ensembles. Since churn is the minority class, model comparison should prioritize Average Precision / PR-AUC and churn recall while tracking precision, F1, ROC-AUC, calibration, and confusion-matrix counts. Final model and threshold choices should reflect business constraints, not accuracy alone.

## 7. References

1. Barsotti, A. et al. (2024). *A Decade of Churn Prediction Techniques in the TelCo Domain: A Survey*. SN Computer Science. https://link.springer.com/article/10.1007/s42979-024-02722-7
2. Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). *New insights into churn prediction in the telecommunication sector: A profit driven data mining approach*. European Journal of Operational Research. https://doi.org/10.1016/j.ejor.2011.09.031
3. *A novel cost-sensitive framework for customer churn predictive modeling* (2015). Decision Analytics. https://link.springer.com/article/10.1186/s40165-015-0014-6
4. *A framework to improve churn prediction performance in retail banking* (2023). Financial Innovation. https://link.springer.com/article/10.1186/s40854-023-00558-3
5. *The Impact of Churn Labelling Rules on Churn Prediction in Telecommunications* (2022). Informatica. https://journals.sagepub.com/doi/full/10.15388/22-INFOR484
6. *Detecting the Risk of Customer Churn in Telecom Sector: A Comparative Study* (2022). Wiley. https://onlinelibrary.wiley.com/doi/10.1155/2022/8534739
7. Scikit-learn developers. *Cross-validation: evaluating estimator performance*. https://scikit-learn.org/stable/modules/cross_validation.html
8. Scikit-learn developers. *Common pitfalls and data leakage*. https://scikit-learn.org/stable/common_pitfalls.html
9. Scikit-learn developers. *Precision-Recall*. https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html
10. Scikit-learn developers. *precision_recall_curve API*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html
11. *A Review on Machine Learning Methods for Customer Churn Prediction and Recommendations for Business Practitioners* (2024). IEEE. https://xplorestaging.ieee.org/document/10531735/citations
