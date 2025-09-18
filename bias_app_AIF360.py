# Install locally before running
# !pip install aif360 tensorflow scikit-learn pandas fairlearn

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate, demographic_parity_difference, equalized_odds_difference
from fairlearn.reductions import ExponentiatedGradient, DemographicParity

# AIF360 imports
from aif360.algorithms.inprocessing import AdversarialDebiasing
from aif360.datasets import StandardDataset
from aif360.metrics import ClassificationMetric
import tensorflow as tf

# ------------------------------
# 1. Load synthetic dataset
# ------------------------------
df = pd.read_csv("synthetic_hiring_bias_dataset.csv")

# ------------------------------
# 2. Prepare data for Fairlearn
# ------------------------------
X = df.drop("LeadershipRole", axis=1)
y = df["LeadershipRole"]

# One-hot encode categorical variables
X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------------------
# 3. Baseline Model (Logistic Regression)
# ------------------------------
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Baseline Accuracy:", accuracy_score(y_test, y_pred))
print("Baseline Demographic Parity Difference:", 
      demographic_parity_difference(y_test, y_pred, sensitive_features=df.loc[y_test.index, "Gender"]))

# ------------------------------
# 4. Fairlearn Mitigation (Exponentiated Gradient with Demographic Parity)
# ------------------------------
mitigator = ExponentiatedGradient(
    estimator=LogisticRegression(max_iter=1000),
    constraints=DemographicParity()
)

mitigator.fit(X_train, y_train, sensitive_features=df.loc[y_train.index, "Gender"])
y_pred_mitigated = mitigator.predict(X_test)

print("\nExponentiated Gradient Accuracy:", accuracy_score(y_test, y_pred_mitigated))
print("Exponentiated Gradient Demographic Parity Difference:",
      demographic_parity_difference(y_test, y_pred_mitigated, sensitive_features=df.loc[y_test.index, "Gender"]))

# ------------------------------
# 5. Preprocess for AIF360 (encode categorical features)
# ------------------------------
df_encoded = df.copy()

# Encode Gender (Male=1, Female=0)
df_encoded["Gender"] = df_encoded["Gender"].map({"Male": 1, "Female": 0})

# One-hot encode Education
df_encoded = pd.get_dummies(df_encoded, columns=["Education"], drop_first=True)

# ------------------------------
# 6. Build StandardDataset for AIF360
# ------------------------------
dataset = StandardDataset(
    df_encoded,
    label_name="LeadershipRole",
    favorable_classes=[1],
    protected_attribute_names=["Gender"],
    privileged_classes=[[1]]   # Male=1
)

# Train/test split for AIF360
train_dataset, test_dataset = dataset.split([0.7], shuffle=True)

# ------------------------------
# 7. Adversarial Debiasing
# ------------------------------
sess = tf.compat.v1.Session()
adv_debiaser = AdversarialDebiasing(
    privileged_groups=[{"Gender": 1}],  # Male
    unprivileged_groups=[{"Gender": 0}],  # Female
    scope_name='debias_classifier',
    debias=True,
    sess=sess
)

adv_debiaser.fit(train_dataset)
preds = adv_debiaser.predict(test_dataset)

# ------------------------------
# 8. Evaluate Adversarial Debiasing
# ------------------------------
metric_adv = ClassificationMetric(
    test_dataset, preds,
    unprivileged_groups=[{"Gender": 0}],
    privileged_groups=[{"Gender": 1}]
)

print("\nAdversarial Debiasing Accuracy:", preds.accuracy())
print("Adversarial Debiasing Disparate Impact:", metric_adv.disparate_impact())
print("Adversarial Debiasing Equal Opportunity Difference:", metric_adv.equal_opportunity_difference())
