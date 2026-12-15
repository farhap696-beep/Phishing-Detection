"""Basic checks for feature extraction, validation and label handling. Run: python tests/test_basic.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from feature_extraction import extract_features, validate_url, FEATURE_NAMES, features_as_row
from utils.preprocessing import normalize_labels

def check(name, cond):
    print(("PASS" if cond else "FAIL"), name); assert cond, name

f = extract_features("https://www.example.com/a")
check("https detected", f["uses_https"] == 1 and f["has_ip_address"] == 0)
f = extract_features("http://192.168.1.5/login/verify")
check("ip + suspicious words", f["has_ip_address"] == 1 and f["suspicious_word_count"] == 2 and f["num_subdomains"] == 0)
f = extract_features("bit.ly/abc")
check("shortener + missing scheme handled", f["is_shortener"] == 1 and f["uses_https"] == 0)
f = extract_features("http://a.b.c.example.tk/x-y-z")
check("subdomains, tld, hyphens", f["num_subdomains"] == 3 and f["suspicious_tld"] == 1 and f["num_hyphens"] == 2)
f = extract_features("http://paypa1.com")
check("digits+letters in domain", f["domain_has_digits_and_letters"] == 1)
for bad in ["", "   ", None, "not a url", "ftp://x.com", "http://", "localhost", "http://[::1", "a" * 3000 + ".com"]:
    check(f"invalid rejected: {str(bad)[:20]!r}", validate_url(bad)[0] is False)
check("row length matches names", len(features_as_row("https://x.com")) == len(FEATURE_NAMES))
lab = normalize_labels(pd.Series(["phishing", "good", "1", "0", "weird"]), phishing_value=1)
check("labels (1=phish)", lab.iloc[:4].tolist() == [1, 0, 1, 0] and pd.isna(lab.iloc[4]))
lab = normalize_labels(pd.Series(["1", "0"]), phishing_value=0)
check("labels (0=phish)", lab.tolist() == [0, 1])
print("ALL PASSED")
