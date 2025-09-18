# Install required packages first (run in your local machine)
#pip install fairlearn #scikit-learn pandas matplotlib

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate, demographic_parity_difference, equalized_odds_difference
from fairlearn.reductions import ExponentiatedGradient, DemographicParity

# ------------------------------
# 1. Load synthetic dataset
# ------------------------------
df = pd.read_csv("synthetic_hiring_bias_dataset.csv")

print(df.head())

# ------------------------------
# 2. Prepare features and labels
# ------------------------------
X = df.drop("LeadershipRole", axis=1)
y = df["LeadershipRole"]

# One-hot encode categorical variables
X_encoded = pd.get_dummies(X, drop_first=True)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42, stratify=y)

# ------------------------------
# 3. Train baseline model
# ------------------------------
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Baseline Accuracy:", accuracy_score(y_test, y_pred))

# ------------------------------
# 4. Bias detection (Fairlearn metrics)
# ------------------------------
sensitive_feature = df.loc[y_test.index, "Gender"]

metric_frame = MetricFrame(
    metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_feature
)

print("\nFairness metrics by Gender:")
print(metric_frame.by_group)

print("\nDemographic parity difference:", demographic_parity_difference(y_test, y_pred, sensitive_features=sensitive_feature))
print("Equalized odds difference:", equalized_odds_difference(y_test, y_pred, sensitive_features=sensitive_feature))

# ------------------------------
# 5. Bias mitigation with ExponentiatedGradient
# ------------------------------
mitigator = ExponentiatedGradient(
    estimator=LogisticRegression(max_iter=1000),
    constraints=DemographicParity()
)

mitigator.fit(X_train, y_train, sensitive_features=df.loc[y_train.index, "Gender"])
y_pred_mitigated = mitigator.predict(X_test)

print("\nMitigated Accuracy:", accuracy_score(y_test, y_pred_mitigated))

# Recalculate fairness metrics after mitigation
metric_frame_mitigated = MetricFrame(
    metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
    y_true=y_test,
    y_pred=y_pred_mitigated,
    sensitive_features=sensitive_feature
)

print("\nFairness metrics by Gender after mitigation:")
print(metric_frame_mitigated.by_group)

print("\nDemographic parity difference (after mitigation):", 
      demographic_parity_difference(y_test, y_pred_mitigated, sensitive_features=sensitive_feature))
print("Equalized odds difference (after mitigation):", 
      equalized_odds_difference(y_test, y_pred_mitigated, sensitive_features=sensitive_feature))
