from data_preprocessing import load_and_preprocess_data

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os


# Create plots folder if it doesn't exist
os.makedirs("static/plots", exist_ok=True)

# Load processed data
X_train, X_test, y_train, y_test = load_and_preprocess_data()


# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "SVM": SVC()
}


best_model = None
best_accuracy = 0

model_names = []
accuracies = []

print("\n========== MODEL COMPARISON ==========\n")


for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    file_name = (
        name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        f"static/plots/{file_name}"
    )

    plt.close()

    # Metrics
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    # Store for comparison graph
    model_names.append(name)
    accuracies.append(accuracy)

    print(f"\n{name} Results")
    print("-" * 40)

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions
    ))

    # Save best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model


# Save best model
joblib.dump(
    best_model,
    "intrusion_detection_model.pkl"
)


# Model comparison graph
plt.figure(figsize=(8, 5))

plt.bar(
    model_names,
    accuracies
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=15)

plt.savefig(
    "static/plots/model_comparison.png"
)

plt.close()


print("\n====================================")
print("Best Model Saved Successfully!")
print("Best Accuracy:", best_accuracy)
print("\nPlots saved in: static/plots/")