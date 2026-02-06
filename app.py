from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# NSL-KDD column names
NSL_KDD_COLUMNS = [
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

# Load trained artifacts
model = joblib.load("intrusion_detection_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    file = request.files['file']

    # Read uploaded CSV (no header)
    df = pd.read_csv(file, header=None)

    # Assign column names
    df.columns = NSL_KDD_COLUMNS

    # Drop unused columns
    df.drop(columns=["difficulty", "label"], inplace=True)

    # One-hot encode categorical columns
    df = pd.get_dummies(df, columns=["protocol_type", "service", "flag"])

    # Align columns with training data
    df = df.reindex(columns=model_columns, fill_value=0)

    # Scale + predict
    df_scaled = scaler.transform(df)
    predictions = model.predict(df_scaled)

    df["Prediction"] = predictions
    df["Prediction"] = df["Prediction"].map({0: "Normal", 1: "Attack"})

    return render_template(
        "result.html",
        tables=[df.head(20).to_html(classes="table table-striped")],
        titles=["Network Traffic Analysis"]
    )


if __name__ == "__main__":
    app.run(debug=True)
