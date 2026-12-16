# Interview guide | Customer churn prediction

[Project overview](../README.md) · [Architecture](architecture.md) · [Experiment report](experiment_report.md)

## Study path

1. [Frame the prediction task](#framing-the-problem) · Questions 1–4
2. [Understand features and training](#features-and-training) · Questions 5–10
3. [Interpret the metrics](#understanding-the-metrics) · Questions 11–17
4. [Explain and reproduce the result](#explanation-and-reproducibility) · Questions 18–21

## Framing the problem

### 1. What does the model predict?

The supervised task estimates the probability of the positive label, `Churn = Yes`, given 19 account and subscription fields. The goal is to rank customers and explore an outreach rule. A real deployment would need a scoring date, a future outcome window and an explicit definition of churn.

### 2. Why include a dummy classifier?

It shows how far a method can get using the class distribution alone. A constant probability equal to training prevalence stays below 0.50, so every decision predicts retention. This achieves 73.46% holdout accuracy and catches zero churners. Accuracy alone hides that failure.

### 3. Why exclude customerID and keep zero-tenure rows?

A unique identifier offers no stable description of a future account. It can encourage memorization. The 11 blank charge totals all belong to zero-tenure customers. Assuming no accrued charges lets us keep new accounts, which are particularly relevant to onboarding. We reject blank totals at positive tenure because the same assumption would be questionable.

### 4. What would data leakage look like here?

Examples include fitting the scaler on the entire CSV, oversampling before splitting, or choosing a threshold after seeing test labels. A real system also risks using information recorded after cancellation. Here preprocessing is fitted within each fold and the holdout enters evaluation only after training choices are frozen. The dataset cannot fully establish when each feature became available.

## Features and training

### 5. How does a pipeline protect validation?

Every fold starts with a clone. Its scaler learns training means and variances, and the encoder learns training categories. Validation records only pass through the learned transformation. The optional sampler operates on training rows during fit. Tests verify disjoint indices and compare the scaler mean against each training partition.

### 6. Why include raw tenure and log tenure?

The first few months may carry more information about churn than another month in a long customer relationship. A linear model using both terms can represent a curved effect. The logarithm uses one plus tenure so zero months is valid. We combine both contributions when explaining tenure.

### 7. What does one-hot encoding do?

A nominal field becomes a set of indicators. For example, Contract yields separate columns for monthly, one-year and two-year plans. This avoids assuming a fixed numerical spacing between categories. Indicators and billing features can be correlated, which complicates the interpretation of individual coefficients.

### 8. How do the classifiers differ?

Logistic regression learns a linear relationship in log-odds. A linear SVM finds a separating margin. KNN uses nearby observations. A tree uses hierarchical rules, while a random forest averages diverse trees. XGBoost and LightGBM add trees sequentially to improve a loss function. The dummy learns only the class prior. See the [search settings](architecture.md) for the exact variants.

### 9. Why compare class weighting and oversampling?

Weighting increases the loss from mistakes on the minority class. Random oversampling increases how often minority examples appear. Both raised recall at 0.50, but both worsened Brier error in the C=1 comparison. Duplicating complete encoded records avoids creating fractional one-hot combinations through interpolation.

### 10. How do you choose a winner without using the test set?

Reserve 20% first. Compare 26 configurations using the same five training folds. Rank by mean validation ROC-AUC and inspect AP, recall, F1, runtime and fold variation. Logistic regression with C=10 scored 0.8503. LightGBM's marginally higher test ROC-AUC is an observation about this holdout. Switching after that observation would turn the test set into another selection set.

## Understanding the metrics

### 11. What is an out-of-fold prediction?

It is a score assigned by a model that excluded that row during fitting. Combining the five validation partitions yields one score per training row. These scores support calibration checks and the F1 threshold search. The winning configuration used those same folds for selection, so an independent test is still important.

### 12. Why can a good ranking have unreliable probabilities?

A monotonic transformation can preserve ordering while shifting every probability. ROC-AUC measures ordering, whereas Brier score averages squared probability error. A reliability curve asks whether customers scoring around 0.30 actually churn about 30% of the time. Here a training-only sigmoid reduced the winner's Brier error by just 0.000024, below the experiment's 0.0001 tolerance.

### 13. How do precision, recall and specificity differ?

Precision asks how many flagged customers churned, here 265/463. Recall asks how many actual churners were flagged, here 265/374. Specificity asks how many customers who stayed were correctly left unflagged, here 837/1,035. Balanced accuracy averages recall and specificity. F1 is the harmonic mean of precision and recall.

### 14. What does Matthews correlation coefficient add?

It summarizes agreement between binary labels and decisions using all four confusion matrix cells. Its range runs from −1 for complete disagreement through 0 for no correlation to +1 for perfect agreement, with a convention needed when a class is never predicted. The selected decisions scored 0.4863.

### 15. Why report both average precision and PR-AUC?

Average precision weights precision values by their recall increments. Trapezoidal PR-AUC interpolates between adjacent points. Coarse predictions can make the two diverge substantially. With the constant baseline, AP equals holdout prevalence, while the artificial endpoint at zero recall inflates the trapezoidal area.

### 16. What does the 0.36 cutoff buy?

It finds 65 extra churners compared with 0.50, at the expense of 97 extra false positives. A team making those 162 additional calls would reach a churner about 40% of the time. Estimating actual retention benefit requires observing how customers respond to an intervention.

### 17. How would you handle a fixed call budget?

Rank eligible customers and evaluate precision and recall at the allowed contact count on validation data. If response data are available, estimate incremental retention value after contact cost. Freeze the rule before measuring it on a fresh cohort. A customer who is almost certain to churn might still be difficult to retain.

## Explanation and reproducibility

### 18. How do native weights, permutation importance and SHAP differ?

Native weights describe the model's internal representation. Permutation importance measures how much a score worsens after disrupting a field. SHAP explains a prediction relative to a reference distribution. For this logistic model, add the baseline and all signed contributions, then apply the logistic function to obtain a probability.

### 19. Does a negative monthly-charge coefficient mean raising prices will reduce churn?

No. Price varies together with internet type, add-ons and other plan characteristics. The coefficient describes a conditional association for a fitted representation. A price intervention could change the whole relationship. Test interventions with a suitable comparison group.

### 20. How would you reproduce and extend the project?

Check the original CSV hash, use the pinned Python environment and seed 42, run the experiment and tests, then run the notebook to compare saved-model predictions with the report. Timing can vary. To extend the work, collect timestamped data, reserve a later evaluation period, audit errors across subgroups and test offers with randomized controls.

### 21. How should I read the bootstrap interval for recall?

The model reached 70.86% of churners. Resampling the held-out customers within each class 1,000 times gave a 95% percentile interval of about 66.04% to 75.40%. This describes variation for a fixed model and class mix. It cannot guarantee performance on future customers or account for retraining.
