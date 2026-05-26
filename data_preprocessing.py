import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# NSL-KDD column names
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


def load_and_preprocess_data():

    # Load dataset
    df = pd.read_csv("KDDTrain+.txt", names=column_names)

    print("Dataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)

    # Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Remove duplicates
    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    after = df.shape[0]

    print(f"\nDuplicates Removed: {before - after}")

    # Convert labels
    df["label"] = df["label"].apply(
        lambda x: 0 if x == "normal" else 1
    )

    # Drop difficulty column
    df.drop("difficulty", axis=1, inplace=True)

    # One-hot encode categorical columns
    categorical_cols = [
        "protocol_type",
        "service",
        "flag"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_cols
    )

    # Features and target
    X = df.drop("label", axis=1)
    y = df["label"]

    # Save model columns for Flask app
    joblib.dump(X.columns, "model_columns.pkl")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    joblib.dump(scaler, "scaler.pkl")

    print("\nPreprocessing Completed Successfully!")

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )