import joblib
import shap
import matplotlib.pyplot as plt
import pandas as pd
import os

from data_preprocessing import (
    load_and_preprocess_data
)

# Create folder
os.makedirs(
    "static/plots",
    exist_ok=True
)

print("Loading data...")

# Load processed data
X_train, X_test, y_train, y_test = (
    load_and_preprocess_data()
)

# Load saved model
model = joblib.load(
    "intrusion_detection_model.pkl"
)

# Load feature names
feature_names = joblib.load(
    "model_columns.pkl"
)
import pandas as pd
sample_size = 1000

X_sample = X_test[:sample_size]


X_sample_df = pd.DataFrame(
    X_sample,
    columns=feature_names
)
print("Generating SHAP explanations...")

# SHAP explainer for Random Forest
explainer = shap.TreeExplainer(model)


# SHAP values
shap_values = explainer(
    X_sample_df
)

# -----------------------------
# 1. SHAP Summary Plot
# -----------------------------
plt.figure(figsize=(10, 6))

shap.plots.beeswarm(
    shap_values[:, :, 1],
    max_display=15,
    show=False
)

plt.savefig(
    "static/plots/shap_summary.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP Summary Plot Saved!")


# -----------------------------
# 2. Feature Importance Plot
# -----------------------------
plt.figure(figsize=(10, 6))

shap.plots.bar(
    shap_values[:, :, 1],
    max_display=15,
    show=False
)

plt.savefig(
    "static/plots/feature_importance.png",
    bbox_inches="tight"
)

plt.close()

print("Feature Importance Plot Saved!")


# -----------------------------
# 3. Explain One Prediction
# -----------------------------

sample_index = 0

# Create SHAP explanation object
explanation = shap.Explanation(
    values=shap_values[sample_index, :, 1],
    base_values=explainer.expected_value[1],
    data=X_sample[sample_index],
    feature_names=feature_names
)

plt.figure(figsize=(10, 6))

shap.plots.waterfall(
    explanation,
    show=False
)

plt.savefig(
    "static/plots/packet_explanation.png",
    bbox_inches="tight"
)

plt.close()

print("Packet Explanation Saved!")