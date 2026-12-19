"""C4: classical router on eval-40 and the comparison table."""
import os
from pathlib import Path
import joblib, mlflow, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
os.chdir(Path(__file__).parent)
DESKS = ["Credit reporting", "Debt collection", "Cards", "Bank and transfers",
         "Mortgage", "Student loan", "Vehicle loan", "Other lending"]
ev = pd.read_csv("eval40.csv")
ev["narrative"] = ev["narrative"].fillna("")
model = joblib.load("classical_router.joblib")
ev["classical"] = model.predict(ev["narrative"])
llm = pd.read_csv("llm_answers.csv").set_index("complaint_id")
ev["llm"] = ev["complaint_id"].map(llm["pred_desk"])
def row(name, col):
    acc = accuracy_score(ev["desk"], ev[col])
    f1 = f1_score(ev["desk"], ev[col], labels=DESKS, average="macro", zero_division=0)
    return {"Router": name, "Accuracy": round(acc, 3), "Macro-F1": round(f1, 3), "Misroutes per 1,000": round((1 - acc) * 1000)}
table = pd.DataFrame([row("TF-IDF + logistic regression", "classical"), row("LLM (prompted)", "llm")])
try:
    md = table.to_markdown(index=False)
except ImportError:  # tabulate not installed
    md = table.to_string(index=False)
print("Scored on your eval-40:\n" + md)
Path("comparison_table.md").write_text("Scored on my eval-40 (40 complaints, 5 per desk):\n\n" + md + "\n")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("halden-triage")
with mlflow.start_run(run_name="c4-classical-on-eval40"):
    r = table.iloc[0]
    mlflow.log_metrics({"eval40_accuracy": r["Accuracy"], "eval40_macro_f1": r["Macro-F1"]})
    mlflow.log_artifact("comparison_table.md")
ev[["complaint_id", "desk", "classical", "llm"]].to_csv("eval40_predictions.csv", index=False)
print("\nSaved comparison_table.md and eval40_predictions.csv")
