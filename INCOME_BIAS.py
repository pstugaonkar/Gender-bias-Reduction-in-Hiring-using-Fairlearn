# ==========================================
# Adult Income Bias Analysis & Mitigation
# ==========================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate
from fairlearn.reductions import ExponentiatedGradient, DemographicParity, GridSearch

# ==========================================
# 2. Load Dataset
# ==========================================
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

data = pd.read_csv(url, names=columns, sep=",\s*", engine='python')
print("Dataset Shape:", data.shape)
data.head()

# ==========================================
# 3. Preprocessing
# ==========================================
# Drop rows with missing values
data.replace('?', np.nan, inplace=True)
data.dropna(inplace=True)

# Encode categorical variables
categorical_cols = data.select_dtypes(include='object').columns
categorical_cols = categorical_cols.drop('income')
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# Encode target
data['income'] = data['income'].apply(lambda x: 1 if x=='>50K' else 0)

# Features & target
X = data.drop('income', axis=1)
y = data['income']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Optional: Scale numeric features
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# ==========================================
# 4. Train Baseline Models
# ==========================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

baseline_results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    baseline_results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")

# ==========================================
# 5. Bias Detection Across Sensitive Groups
# ==========================================
sensitive_features = ['sex', 'race']

for sf in sensitive_features:
    print(f"\nBias Analysis for {sf}:")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        mf = MetricFrame(
            metrics={"accuracy": accuracy_score, "selection_rate": selection_rate, "true_positive_rate": true_positive_rate},
            y_true=y_test,
            y_pred=y_pred,
            sensitive_features=X_test[sf]
        )
        print(f"\n{name} metrics by {sf}:")
        print(mf.by_group)

        # Visualization
        mf.by_group['selection_rate'].plot(kind='bar', title=f'{name} - Selection Rate by {sf}')
        plt.ylabel("Selection Rate")
        plt.show()

# ==========================================
# 6. Bias Mitigation with Fairlearn
# ==========================================
# Example: Logistic Regression with Exponentiated Gradient (Demographic Parity)
sf = 'sex'  # sensitive feature
base_model = LogisticRegression(max_iter=1000)

mitigator = ExponentiatedGradient(
    estimator=base_model,
    constraints=DemographicParity()
)

mitigator.fit(X_train, y_train, sensitive_features=X_train[sf])
y_pred_mitigated = mitigator.predict(X_test)

# Metrics after mitigation
mf_mitigated = MetricFrame(
    metrics={"accuracy": accuracy_score, "selection_rate": selection_rate, "true_positive_rate": true_positive_rate},
    y_true=y_test,
    y_pred=y_pred_mitigated,
    sensitive_features=X_test[sf]
)

print("\nMetrics after Fairlearn Mitigation (Demographic Parity) by sex:")
print(mf_mitigated.by_group)

# Visualization before vs after mitigation
baseline_selection_rate = MetricFrame(
    metrics=selection_rate,
    y_true=y_test,
    y_pred=models['Logistic Regression'].predict(X_test),
    sensitive_features=X_test[sf]
).by_group

mitigated_selection_rate = mf_mitigated.by_group['selection_rate']

df_viz = pd.DataFrame({
    'Before Mitigation': baseline_selection_rate,
    'After Mitigation': mitigated_selection_rate
})

df_viz.plot(kind='bar', title='Selection Rate Before & After Mitigation (Sex)')
plt.ylabel('Selection Rate')
plt.show()

# ==========================================
# 7. Feature Sensitivity / Dataset Manipulation
# ==========================================
# Remove sensitive feature
X_train_no_sf = X_train.drop(sf, axis=1)
X_test_no_sf = X_test.drop(sf, axis=1)

model_no_sf = LogisticRegression(max_iter=1000)
model_no_sf.fit(X_train_no_sf, y_train)
y_pred_no_sf = model_no_sf.predict(X_test_no_sf)

mf_no_sf = MetricFrame(
    metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
    y_true=y_test,
    y_pred=y_pred_no_sf,
    sensitive_features=X_test[sf]
)

print("\nMetrics after removing sensitive feature:")
print(mf_no_sf.by_group)

# ==========================================
# 8. Dataset Balancing Example (Optional)
# ==========================================
from sklearn.utils import resample

# Separate majority and minority classes
majority = data[data.income==0]
minority = data[data.income==1]

# Upsample minority
minority_upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=42)
data_balanced = pd.concat([majority, minority_upsampled])

X_bal = data_balanced.drop('income', axis=1)
y_bal = data_balanced['income']

X_train_bal, X_test_bal, y_train_bal, y_test_bal = train_test_split(X_bal, y_bal, test_size=0.2, random_state=42, stratify=y_bal)

# Train Logistic Regression on balanced data
model_bal = LogisticRegression(max_iter=1000)
model_bal.fit(X_train_bal, y_train_bal)
y_pred_bal = model_bal.predict(X_test_bal)

# Check metrics by sex
mf_bal = MetricFrame(
    metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
    y_true=y_test_bal,
    y_pred=y_pred_bal,
    sensitive_features=X_test_bal[sf]
)

print("\nMetrics on balanced dataset by sex:")
print(mf_bal.by_group)
mf_bal.by_group['selection_rate'].plot(kind='bar', title='Selection Rate on Balanced Dataset (Sex)')
plt.ylabel('Selection Rate')
plt.show()
