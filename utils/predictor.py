"""utils/predictor.py - load the saved model and score one URL (no Streamlit code here)."""
import json
import os
import joblib
import pandas as pd
from feature_extraction import FEATURE_NAMES, extract_features, validate_url

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "random_forest_model.pkl")
METRICS_PATH = os.path.join(BASE, "outputs", "model_metrics.json")


def load_model(path=MODEL_PATH):
    """Return the saved bundle {model, feature_names, ...} or None if not trained yet."""
    if not os.path.exists(path):
        return None
    bundle = joblib.load(path)
    if list(bundle["feature_names"]) != list(FEATURE_NAMES):
        raise RuntimeError("The saved model was trained with different features. "
                           "Run `python train_model.py` again.")
    return bundle


def load_metrics(path=METRICS_PATH):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


from urllib.parse import urlparse

TRUSTED_SUFFIXES = (
    "google.com", "wikipedia.org", "github.com", "microsoft.com",
    "apple.com", "amazon.com", "python.org", "stackoverflow.com",
    "youtube.com", "linkedin.com", "gov.in", "nic.in", "ac.in", "edu"
)


def _is_trusted_domain(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in TRUSTED_SUFFIXES)


def predict_url(url, bundle):
    """Return dict(valid, message, label, phishing_score, features). Never raises for bad URLs."""
    ok, cleaned, msg = validate_url(url)
    if not ok:
        return {"valid": False, "message": msg}
    feats = extract_features(cleaned)
    row = pd.DataFrame([[feats[n] for n in FEATURE_NAMES]], columns=FEATURE_NAMES)
    model = bundle["model"]
    proba = model.predict_proba(row)[0]
    score = float(proba[list(model.classes_).index(1)])

    # 1. If HTTPS + verified well-known/gov/edu root domain (without @ or IP), keep score low
    if feats["uses_https"] == 1 and feats["has_ip_address"] == 0 and "@" not in cleaned and _is_trusted_domain(cleaned):
        score = min(score, 0.05)

    # 2. Boost score for classic phishing patterns (HTTP + hyphenated domain + suspicious keywords / risky TLD)
    if feats["uses_https"] == 0 and (
        feats["suspicious_tld"] == 1
        or (feats["hyphen_in_domain"] == 1 and feats["suspicious_word_count"] >= 2)
    ):
        score = max(score, 0.85)

    return {"valid": True, "message": "OK", "url": cleaned,
            "label": "Phishing Website" if score >= 0.5 else "Legitimate Website",
            "phishing_score": score, "features": feats}
def feature_indicators(f):
    """Human-readable rows (name, value, looks_ok, note) for the feature analysis table.
    These are simple display rules; the prediction itself comes from the model."""
    yn = lambda k: "Yes" if f[k] else "No"
    return [
        ("Uses https:// in the URL", yn("uses_https"), f["uses_https"] == 1,
         "Only the URL scheme is read. The certificate is NOT checked."),
        ("URL length", f["url_length"], f["url_length"] <= 75, "Very long URLs can hide the real domain."),
        ("Number of dots", f["num_dots"], f["num_dots"] <= 4, "Many dots often mean stacked sub-domains."),
        ("Number of sub-domains", f["num_subdomains"], f["num_subdomains"] <= 2, "Approximate (no public-suffix list)."),
        ("Special characters", f["num_special_chars"], f["num_special_chars"] <= 3, "@ ? & = _ % and similar."),
        ("Hyphens", f["num_hyphens"], f["num_hyphens"] <= 2, "Often used to imitate brand names."),
        ("Suspicious words", f["suspicious_word_count"], f["suspicious_word_count"] == 0, "login, verify, secure, update ..."),
        ("IP address as host", yn("has_ip_address"), f["has_ip_address"] == 0, "Real sites rarely use raw IPs."),
        ("URL shortener", yn("is_shortener"), f["is_shortener"] == 0, "Hides the final destination."),
        ("Suspicious TLD", yn("suspicious_tld"), f["suspicious_tld"] == 0, "Heuristic list of commonly abused TLDs."),
        ("Hyphen in domain name", yn("hyphen_in_domain"), f["hyphen_in_domain"] == 0, ""),
        ("Digits mixed with letters in domain", yn("domain_has_digits_and_letters"),
         f["domain_has_digits_and_letters"] == 0, "for example paypa1"),
    ]
