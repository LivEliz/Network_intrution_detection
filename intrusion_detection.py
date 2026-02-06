import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import joblib


column_names = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]



# Load dataset
df = pd.read_csv(
    "KDDTrain+.txt",
    names=column_names
)

# Basic checks
print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

# Convert labels: normal -> 0, attack -> 1
df["label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

print("Label value counts:")
print(df["label"].value_counts())

df.drop("difficulty", axis=1, inplace=True)

# Identify categorical columns
categorical_cols = ["protocol_type", "service", "flag"]

# One-hot encode categorical features
df_encoded = pd.get_dummies(df, columns=categorical_cols)

print("Shape after encoding:", df_encoded.shape)


# Separate features and target
X = df_encoded.drop("label", axis=1)
y = df_encoded["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set size:", X_train.shape)
print("Testing set size:", X_test.shape)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Initialize model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# Train Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

# Predictions
rf_pred = rf_model.predict(X_test_scaled)

# Evaluation
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
print("\nRandom Forest Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("\nRandom Forest Classification Report:\n", classification_report(y_test, rf_pred))

# Save the trained Random Forest model
joblib.dump(rf_model, "intrusion_detection_model.pkl")

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully!")

loaded_model = joblib.load("intrusion_detection_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

sample_pred = loaded_model.predict(X_test_scaled[:5])
print("Sample predictions:", sample_pred)

joblib.dump(X.columns, "model_columns.pkl")


