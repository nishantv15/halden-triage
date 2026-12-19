"""C2: TF-IDF + logistic regression router, tracked in MLflow."""
from pathlib import Path
import os
import joblib
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SEED = 42  # same seed and split as C1
ROOT = Path(__file__).parent
os.chdir(ROOT)

df = pd.read_csv("data/halden_sample.csv")
df["narrative"] = df["narrative"].fillna("")
train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["desk"])

params = {"ngram_range": (1, 1), "min_df": 2, "C": 1.0, "class_weight": None, "max_iter": 1000}
model = make_pipeline(
    TfidfVectorizer(ngram_range=params["ngram_range"], min_df=params["min_df"]),
    LogisticRegression(C=params["C"], class_weight=params["class_weight"], max_iter=params["max_iter"]),
)
model.fit(train["narrative"], train["desk"])  # learns from training data only
pred = model.predict(test["narrative"])

accuracy = accuracy_score(test["desk"], pred)
macro_f1 = f1_score(test["desk"], pred, average="macro")
desks = sorted(df["desk"].unique())
matrix = pd.DataFrame(confusion_matrix(test["desk"], pred, labels=desks), index=desks, columns=desks)
report = classification_report(test["desk"], pred, digits=3)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("halden-triage")
with mlflow.start_run(run_name="c2-tfidf-logreg-baseline"):
    mlflow.log_params({**params, "seed": SEED, "test_size": 0.2})
    mlflow.log_metrics({"accuracy": accuracy, "macro_f1": macro_f1})
    mlflow.log_text(matrix.to_csv(), "confusion_matrix.csv")
    mlflow.log_text(report, "classification_report.txt")

joblib.dump(model, "classical_router.joblib")  # saved for C4
print(f"Accuracy: {accuracy:.3f}\nMacro-F1: {macro_f1:.3f}\n")
print(report)
print("Confusion matrix (rows = true desk, columns = predicted):")
print(matrix.to_string())
