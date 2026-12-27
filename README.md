# Offline Bangla Scam SMS Detector

How small can a Bangla scam SMS detector get while still working offline on a low-cost device, and how well does it hold up on scam types it has not seen?

This repository contains the code, data splits and results for our CSC 4233 (Natural Language Processing) final project at American International University-Bangladesh (AIUB).

## Team

| Name | Student ID | Contribution |
|---|---|---|
| Afnan Sultan Trino | 23-55524-3 | |
| Farnaz Faria | 23-54326-3 | |
| Progga Fariba Haque | 23-53232-3 | |
| Sadia Ferdous | 23-55534-3 | |

## Problem

Scam SMS in Bangla (fake bKash or Nagad alerts, lottery and prize messages, fake job offers, investment schemes) reach millions of mobile users in Bangladesh. Many of these users have low-end Android phones and limited internet. A useful detector should therefore be small, fast on a CPU and able to run without a network connection.

We study three questions.

1. **RQ1:** How much can a Bangla Transformer be compressed (distillation and INT8 quantization) before its accuracy drops?
2. **RQ2:** How well do the models generalize to other datasets and to new scam types?
3. **RQ3:** How large and how fast are the models on an ordinary laptop CPU with a single thread?

## Datasets

| Dataset | Use | Messages after cleaning |
|---|---|---|
| BTTC | Main train, validation and test (70/15/15, stratified by label and source) | 10,249 |
| BangalaBarta | 40% added to training, 10% to validation, 50% held out as a test set | 1,121 |
| Financial Scams | Fully unseen test set (Bangla, English and Banglish) | 520 |

Labels were mapped to two classes. Scam = SPAM (BTTC), smish (BangalaBarta) and scam (Financial Scams). Not-scam = HAM and PROMO (BTTC), normal and promo (BangalaBarta) and ham (Financial Scams).

Preprocessing: Bangla digits converted to English digits, URLs replaced with `[URL]`, phone numbers replaced with `[PHONE]`, exact duplicates and texts with conflicting labels removed, and BangalaBarta messages that also appear in BTTC removed. All splits use seed 42 and are saved in `data_processed/` so every model uses the same data.

**Why the mixed split:** in BTTC, 89.7% of the scam messages in the training set come from Telegram, their median length is 48 words and none contain a phone number. A model trained on BTTC alone learned this style instead of scam content and failed on short SMS phishing (baseline macro-F1 on BangalaBarta fell from 0.9397 to 0.7248). Adding part of BangalaBarta to training fixed this.

## Models

| Role | Model |
|---|---|
| Conventional baseline | TF-IDF (character 2–5 grams and word 1–2 grams) + Logistic Regression |
| Comparison C1 | XLM-RoBERTa-base, full fine-tuning |
| Comparison C2 (teacher) | BanglaBERT (`csebuetnlp/banglabert`), full fine-tuning |
| **Primary** | 4-layer BanglaBERT student (layers 0, 4, 8, 11), knowledge distillation from the teacher, then INT8 dynamic quantization |
| Ablation A1 | Same student without distillation (labels only), INT8 |
| Ablation A2 | Same distilled student without quantization (FP32) |

Distillation loss: 0.5 × cross-entropy + 0.5 × T² × KL divergence between student and teacher, with temperature T = 2. Hyperparameters were chosen on the validation set and each test set was evaluated once.

## Results

Macro-F1 on each test set. Size is the saved model weights. Latency is the median time for one message on an Intel Core i5-1145G7 laptop CPU with one thread. All results are from a single run with seed 42.

| Model | Parameters | Size (MB) | Latency (ms) | BTTC test | BangalaBarta test | Financial Scams (unseen) |
|---|---|---|---|---|---|---|
| TF-IDF + LR | – | 5.9 | 1.07 | 0.9473 | 0.9397 | 0.6029 |
| XLM-R base | 278.0 M | 1112.2 | 136.1* | 0.9483 | 0.9187 | 0.6544 |
| BanglaBERT (teacher) | 110.6 M | 442.5 | 89.88 | 0.9491 | 0.9546 | 0.6918 |
| **Primary: student KD + INT8** | 53.9 M | 129.0 | 12.35 | 0.9505 | 0.9452 | 0.6489 |
| A1: student, no KD + INT8 | 53.9 M | 129.0 | 12.02 | 0.9506 | 0.9323 | 0.5604 |
| A2: student KD, FP32 | 53.9 M | 215.7 | 30.85 | 0.9484 | 0.9431 | 0.6196 |

\* XLM-R latency was measured on the Google Colab CPU, not on the laptop.

![Model size against macro-F1](results/size_vs_f1.png)

## Repository structure

```
NLP_Scam_Detector_Project/
├── README.md
├── BTTC.csv                                     original dataset
├── BangalaBarta bangla_spam_sms smishing.csv    original dataset
├── Financial scams detection dataset.csv        original dataset
├── data_processed/                   frozen splits used by every model
├── notebooks/
│   ├── 01_data_and_baseline.ipynb    cleaning, splits, TF-IDF + LR baseline
│   ├── 02_banglabert_teacher.ipynb   BanglaBERT fine-tuning (teacher, C2)
│   ├── 03_student_distill_quantize.ipynb   primary model, A1 and A2
│   ├── 04_xlmr_comparison.ipynb      XLM-R base (C1)
│   └── 05_error_analysis.ipynb       error analysis
├── Scripts/
│   └── latency_laptop.py             single-thread CPU latency on a laptop
└── results/
    ├── results_all_models.csv
    ├── results_latency_laptop.csv
    └── size_vs_f1.png
```

## How to run

1. Open the notebooks in Google Colab in order (01 to 05). Notebooks 02 to 05 need a T4 GPU (Runtime → Change runtime type).
2. Notebooks 02 and 03 save the trained models to Google Drive under `NLP_Scam_Project/`. Notebook 05 and the latency script load them from there.
3. For the laptop latency test, download `banglabert_teacher`, `student_kd` and `student_no_kd` from Drive into a `models/` folder next to `Scripts/latency_laptop.py`, then run:

```
pip install "torch<2.10" transformers scikit-learn pandas joblib
pip install https://github.com/csebuetnlp/normalizer/archive/refs/heads/main.zip
python latency_laptop.py
```

## Limitations

- Every result comes from one training run, so run-to-run variation is not reported.
- The Financial Scams set is small (101 messages in Bangla script) and some of its labels look questionable. Small differences on it should not be over-read.
- In BTTC, SPAM does not always mean scam. Some messages labelled SPAM are ordinary advertisements or notices.
- Only the Linear layers are quantized to INT8. The embedding layer stays in FP32 and makes up most of the 129 MB.
- The models have not yet been tested on an Android phone.
