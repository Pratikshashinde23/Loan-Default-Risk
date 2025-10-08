# ==============================
# Loan Default Risk Classification (DT & RF)
# ==============================

# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==============================
# 1. Load Dataset
# ==============================
data = pd.read_csv("loan_data.csv")

print("✅ Dataset Loaded Successfully!")
print("Shape of Dataset:", data.shape)

# ==============================
# 2. Data Preprocessing
# ==============================
data.fillna(data.mean(numeric_only=True), inplace=True)

# Encode categorical variables
le = LabelEncoder()
for col in data.select_dtypes(include=['object']).columns:
    data[col] = le.fit_transform(data[col])

# ==============================
# 3. Split Data
# ==============================
X = data.drop("not.fully.paid", axis=1)
y = data["not.fully.paid"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==============================
# 4. Feature Scaling
# ==============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==============================
# 5A. Decision Tree Classifier
# ==============================
dt_model  = DecisionTreeClassifier(criterion='gini', random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

# ==============================
# 5B. Random Forest Classifier
# ==============================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# ==============================
# 6. Evaluation
# ==============================
print("\n🎯 Model Performance Comparison\n")

print("===== Decision Tree =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred_dt), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, y_pred_dt), 3))
print("\nClassification Report (Decision Tree):\n", classification_report(y_test, y_pred_dt))

print("\n===== Random Forest =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred_rf), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, y_pred_rf), 3))
print("\nClassification Report (Random Forest):\n", classification_report(y_test, y_pred_rf))

# ==============================
# 7. Cross-Validation
# ==============================
cv_dt = cross_val_score(dt_model, X, y, cv=5)
cv_rf = cross_val_score(rf_model, X, y, cv=5)

print("\n📊 Average Cross-Validation Scores:")
print("Decision Tree:", round(cv_dt.mean(), 3))
print("Random Forest:", round(cv_rf.mean(), 3))

# ==============================
# 8. Confusion Matrices
# ==============================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, fmt='d', cmap='Oranges', ax=axes[0])
axes[0].set_title("Decision Tree Confusion Matrix")
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap='Blues', ax=axes[1])
axes[1].set_title("Random Forest Confusion Matrix")
plt.show()

# ==============================
# 9. Feature Importance (Random Forest)
# ==============================
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).plot(kind='bar', figsize=(10, 5))
plt.title("Feature Importance (Random Forest)")
plt.show()

# ==============================
# 10. Save Both Models
# ==============================
import joblib
joblib.dump(dt_model, "loan_default_decision_tree.pkl")
joblib.dump(rf_model, "loan_default_random_forest.pkl")
print("\n💾 Models saved successfully!")
