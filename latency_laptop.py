"""
Laptop CPU benchmark for the Bangla scam SMS detector (single thread, batch size 1).

Folder layout (put this script next to a "models" folder copied from Google Drive):
    latency_laptop.py
    models/
        banglabert_teacher/     (from Drive: NLP_Scam_Project/banglabert_teacher)
        student_kd/             (from Drive: NLP_Scam_Project/student_kd)
        student_no_kd/          (from Drive: NLP_Scam_Project/student_no_kd)

Setup (Command Prompt, once):
    pip install "torch<2.10" transformers scikit-learn pandas joblib
    pip install https://github.com/csebuetnlp/normalizer/archive/refs/heads/main.zip

Run:
    python latency_laptop.py

Output: results_latency_laptop.csv
"""
import os, copy, time, platform
import numpy as np, pandas as pd, torch, joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from normalizer import normalize

SEED = 42
N_MSG = 200          # messages timed per model
MAX_LEN = 128
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
BASE = "https://raw.githubusercontent.com/Afnan-Sultan-Trino/NLP_Scam_Detector_Project/main/data_processed/"

torch.set_num_threads(1)
print("CPU:", platform.processor(), "| torch", torch.__version__, "| threads", torch.get_num_threads())

# Same 200 test messages for every model
test = pd.read_csv(BASE + "bttc_test.csv")
texts = test.text.sample(N_MSG, random_state=SEED).astype(str).tolist()
mixed_train = pd.read_csv(BASE + "mixed_train.csv")


def file_mb(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 1e6
    return os.path.getsize(path) / 1e6


def time_calls(fn, inputs):
    for x in inputs[:10]:               # warm-up
        fn(x)
    t = []
    for x in inputs:
        s = time.perf_counter(); fn(x); t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t)), 1000 / float(np.mean(t))


rows = []

# 1. Baseline: TF-IDF + LR (C = 10, the setting chosen on mixed validation)
feats = make_union(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000),
    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+"))
baseline = make_pipeline(feats, LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))
baseline.fit(mixed_train.text, mixed_train.label)
joblib.dump(baseline, "baseline_tfidf_lr.joblib")
ms, tput = time_calls(lambda t: baseline.predict_proba([t]), texts)
rows.append({"model": "Baseline TF-IDF + LR", "size_MB": round(file_mb("baseline_tfidf_lr.joblib"), 1),
             "median_ms": round(ms, 2), "msgs_per_s": round(tput, 1)})
print(rows[-1])

# 2. Transformer models
tok = AutoTokenizer.from_pretrained(os.path.join(MODELS_DIR, "student_kd"))
encs = [tok(normalize(t), truncation=True, max_length=MAX_LEN, return_tensors="pt") for t in texts]


def quantize(m):
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(m), {torch.nn.Linear}, dtype=torch.qint8)


def saved_mb(m):
    torch.save(m.state_dict(), "tmp.pt"); s = file_mb("tmp.pt"); os.remove("tmp.pt"); return s


teacher = AutoModelForSequenceClassification.from_pretrained(os.path.join(MODELS_DIR, "banglabert_teacher")).eval()
student_kd = AutoModelForSequenceClassification.from_pretrained(os.path.join(MODELS_DIR, "student_kd")).eval()
student_no_kd = AutoModelForSequenceClassification.from_pretrained(os.path.join(MODELS_DIR, "student_no_kd")).eval()

transformers_to_test = {
    "BanglaBERT teacher (FP32)": teacher,
    "Primary: student KD + INT8": quantize(student_kd),
    "A1: student no-KD + INT8": quantize(student_no_kd),
    "A2: student KD, FP32": student_kd,
}
with torch.no_grad():
    for name, m in transformers_to_test.items():
        ms, tput = time_calls(lambda e: m(**e), encs)
        rows.append({"model": name, "size_MB": round(saved_mb(m), 1), "median_ms": round(ms, 2), "msgs_per_s": round(tput, 1)})
        print(rows[-1])

out = pd.DataFrame(rows)
out.insert(1, "device", f"{platform.processor()} | 1 thread")
out.to_csv("results_latency_laptop.csv", index=False)
print("\n", out.to_string(index=False))
print("\nSaved results_latency_laptop.csv")
