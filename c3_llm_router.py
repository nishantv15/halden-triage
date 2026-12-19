"""C3: LLM router scored on my eval-40."""
import json, os, re, ssl, time, urllib.request, urllib.error
from pathlib import Path
import pandas as pd
import mlflow
from sklearn.metrics import accuracy_score, f1_score

# ---------------- CONFIG ----------------
PROVIDER = "gemini"                 # "gemini" or "groq"
GEMINI_MODEL_HINT = "flash-lite"    # script picks a listed Gemini model containing this text
GROQ_MODEL = "openai/gpt-oss-20b"
MAX_CHARS = 3000                    # long complaints are cut to save tokens
PAUSE_SECONDS = 6                   # pause between calls (free tier limits)
RUN_NAME = "c3-llm-router-v1"
# ----------------------------------------
ROOT = Path(__file__).parent
os.chdir(ROOT)
DESKS = ["Credit reporting", "Debt collection", "Cards", "Bank and transfers",
         "Mortgage", "Student loan", "Vehicle loan", "Other lending"]

PROMPT = """You route customer complaints for a lender to exactly one of eight desks.

Desks:
- Credit reporting: credit reports, credit scores, errors on a credit file, disputes with credit bureaus
- Debt collection: debt collectors, collection calls or letters, debts the customer says are not theirs
- Cards: credit cards and prepaid cards
- Bank and transfers: checking or savings accounts, money transfers, virtual currency, money services
- Mortgage: home loans
- Student loan: student loans
- Vehicle loan: car loans or leases
- Other lending: payday, title, personal or advance loans, debt or credit management

Reply with ONLY the desk name, exactly as written above, and nothing else.

Complaint:
{complaint}"""

env = {}
for line in open(".env"):
    m = re.match(r"^([A-Z_]+)=(.*)$", line.strip())
    if m:
        env[m[1]] = m[2].strip().strip("\"'")

CTX = ssl.create_default_context()
try:
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    pass

calls = 0  # every call counts, retries included

def http(url, body=None, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json", "User-Agent": "halden-triage/1.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=60, context=CTX) as f:
        return json.load(f)

def pick_gemini_model():
    d = http("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200&key=" + env["GEMINI_API_KEY"])
    names = [m["name"].split("/")[1] for m in d["models"]
             if "generateContent" in m.get("supportedGenerationMethods", []) and GEMINI_MODEL_HINT in m["name"]]
    names = [n for n in names if "preview" not in n] or names
    print("Gemini models matching hint:", names)
    return sorted(names)[-1]

MODEL = pick_gemini_model() if PROVIDER == "gemini" else GROQ_MODEL
print("Provider:", PROVIDER, "| Model:", MODEL)

def ask(prompt):
    global calls
    for attempt in range(3):  # first try plus up to 2 retries, all counted
        calls += 1
        try:
            if PROVIDER == "gemini":
                d = http(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                         {"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"temperature": 0, "maxOutputTokens": 50}},
                         {"x-goog-api-key": env["GEMINI_API_KEY"]})
                return d["candidates"][0]["content"]["parts"][0]["text"].strip()
            d = http("https://api.groq.com/openai/v1/chat/completions",
                     {"model": MODEL, "temperature": 0, "max_tokens": 200,
                      "messages": [{"role": "user", "content": prompt}]},
                     {"Authorization": "Bearer " + env["GROQ_API_KEY"]})
            return (d["choices"][0]["message"]["content"] or "").strip()
        except urllib.error.HTTPError as e:
            print("  HTTP", e.code, "- waiting 30s")
            if e.code == 429 and attempt < 2:
                time.sleep(30); continue
            return "ERROR HTTP %s" % e.code
        except Exception as e:
            print("  error:", str(e)[:100])
            time.sleep(5)
    return "ERROR"

def to_desk(text):
    """Mapping rule: exact match after trimming and lower-casing; else the one desk name found inside; else UNPARSEABLE."""
    t = re.sub(r"[^a-z ]", "", text.lower()).strip()
    for d in DESKS:
        if t == d.lower():
            return d
    found = [d for d in DESKS if d.lower() in text.lower()]
    return found[0] if len(found) == 1 else "UNPARSEABLE"

if __name__ == "__main__":
    ev = pd.read_csv("eval40.csv")
    rows = []
    for i, r in ev.iterrows():
        raw = ask(PROMPT.format(complaint=str(r["narrative"])[:MAX_CHARS]))
        rows.append({"complaint_id": r["complaint_id"], "true_desk": r["desk"], "raw_answer": raw, "pred_desk": to_desk(raw)})
        print(f"{i+1:2d}/40 true={r['desk']:<18} raw={raw[:40]!r} -> {rows[-1]['pred_desk']}")
        time.sleep(PAUSE_SECONDS)
    out = pd.DataFrame(rows)
    out.to_csv("llm_answers.csv", index=False)
    acc = accuracy_score(out.true_desk, out.pred_desk)
    f1 = f1_score(out.true_desk, out.pred_desk, labels=DESKS, average="macro", zero_division=0)
    bad = int((out.pred_desk == "UNPARSEABLE").sum())
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("halden-triage")
    with mlflow.start_run(run_name=RUN_NAME):
        mlflow.log_params({"provider": PROVIDER, "model": MODEL, "temperature": 0, "max_chars": MAX_CHARS, "calls_used": calls})
        mlflow.log_metrics({"eval40_accuracy": acc, "eval40_macro_f1": f1, "unparseable": bad})
        mlflow.log_text(PROMPT, "prompt.txt")
        mlflow.log_artifact("llm_answers.csv")
    Path("prompt_v1.txt").write_text(PROMPT)
    print(f"\nAccuracy {acc:.3f} | macro-F1 {f1:.3f} | unparseable {bad} | calls used {calls}")
