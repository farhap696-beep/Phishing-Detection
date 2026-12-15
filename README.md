# Phishing Website Detection Using Machine Learning

A Streamlit dashboard that screens a website URL as **Phishing** or **Legitimate** using a Random Forest
trained on a labelled URL dataset.

> **Status:** the code is complete, but **no dataset or trained model is included**. You must add a real
> labelled dataset and run `python train_model.py` once. All metrics shown in the app come from that run.

## 1. Introduction
Phishing is an attack where a fake website imitates a trusted one (bank, shop, email login) to steal passwords and money.

## 2. Problem statement
Fake sites are cheap to create and appear daily; users cannot check every link by hand. An automatic, fast first check is needed.

## 3. Objectives
- Detect phishing vs legitimate websites from the URL.
- Identify suspicious URL patterns and show them to the user.
- Give a quick result without opening the page.
- Report honest performance metrics from a held-out test set.

## 4. Proposed solution
Convert each URL into 22 numeric features, train a Random Forest, save it with Joblib, and load it in the dashboard for real-time prediction.

## 5. Technologies
Python, Pandas, NumPy, Scikit-learn (RandomForestClassifier), Matplotlib, Joblib, Streamlit.

## 6. System architecture
```
URL -> validation -> feature_extraction.py -> Random Forest (models/random_forest_model.pkl) -> result + score
dataset CSV -> utils/preprocessing.py -> train_model.py -> model + outputs/ (metrics, charts)
```
```
phishing_detection/
├── app.py                  Streamlit dashboard (loads the model only)
├── train_model.py          cleaning, training, evaluation, saving
├── feature_extraction.py   the ONE feature extractor used by training and prediction
├── requirements.txt
├── dataset/phishing_dataset.csv   <- you add this
├── models/random_forest_model.pkl <- created by train_model.py
├── utils/preprocessing.py  load/clean dataset, normalise labels
├── utils/predictor.py      load model, score one URL, feature indicators
├── outputs/                confusion_matrix.png, model_metrics.png, feature_importance.png, model_metrics.json
├── tests/test_basic.py     feature/validation/label checks
└── .streamlit/config.toml  dark navy theme
```

## 7. Dataset
You need a CSV with a **URL column** and a **label column**. Column names are auto-detected
(`url/URL/link`, `label/Label/status/result/class`). Labels can be text (`phishing`/`bad`, `legitimate`/`good`)
or numbers. **Numeric meaning differs between datasets**, so tell the trainer which number is phishing:
`--phishing-value 1` (default) or `--phishing-value 0`.

Example:
```
url,label
https://www.wikipedia.org/,legitimate
http://secure-login.example-bank.tk/verify?id=1,phishing
```
Options (please verify each dataset's own documentation for its label meaning and licence):
- **PhiUSIIL Phishing URL dataset** (UCI Machine Learning Repository) - contains URLs with labels. I believe label `1` means *legitimate* there, so you would run with `--phishing-value 0 --url-col URL --label-col label`; confirm in its documentation.
- **Kaggle "Phishing Site URLs"** style files (URL + `good`/`bad`) - work directly.
- Build your own: phishing URLs from PhishTank/OpenPhish feeds + legitimate URLs from a top-sites list such as Tranco.
- Note: the classic UCI *"Phishing Websites"* (2015) dataset has **pre-computed features and no URL column**, so it cannot be used with this URL-based extractor.

Save the file as `dataset/phishing_dataset.csv` (or pass `--data path`).

## 8. Feature extraction (22 features)
URL length, hostname length, path length, https in URL, dots, special characters, hyphens, `@`, `=`, `?`, `//`, digits, digit ratio,
suspicious words (login, verify, secure, update, ...), IP address as host, number of sub-domains, URL shortener, suspicious TLD,
hyphen in domain, digits mixed with letters in domain, punycode (`xn--`), explicit port.
Only URL **text** is read. There is **no live SSL-certificate, WHOIS/domain-age or reputation check**; "https" means the URL starts with `https://`.

## 9. Random Forest
Many decision trees, each trained on a random sample of data and features; each tree votes and the majority is the prediction.
The dashboard "model phishing score" is the share of trees voting phishing - an estimate, not a calibrated probability.

## 10. Installation
```
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 11. How to run
```
python tests/test_basic.py                  # optional sanity checks
python train_model.py                       # trains, evaluates, saves model + outputs/
python train_model.py --data my.csv --url-col URL --label-col label --phishing-value 0   # other datasets
streamlit run app.py
```
Before training, the app opens but shows "No trained model found". Invalid input (empty, spaces, `ftp://`, no host) shows a message instead of crashing.

## 12. Model evaluation
`train_model.py` uses a stratified 80/20 split and writes accuracy, precision, recall, F1, confusion matrix and the classification report
to `outputs/model_metrics.json`, plus charts. The **Model Performance** page displays these exact files.

## 13. Limitations
- URL-only: phishing pages on clean-looking addresses can be missed; unusual legitimate URLs can be flagged.
- Dataset bias: if phishing and legitimate URLs come from different sources, the model may learn the source rather than phishing (e.g. https, path length). Test on URLs from a different source.
- Domain parsing is approximate (no public-suffix list); the TLD and shortener lists are short heuristics.
- Results can degrade as attacker styles change. The output is a screening hint, never proof of safety.

## 14. Future scope
Browser extension, WHOIS domain age and certificate checks, page-content features, deep-learning models, periodic retraining with fresh data.
