"""feature_extraction.py
Single source of truth for URL features. Both training (train_model.py) and
prediction (app.py via utils/predictor.py) import from here, so the logic is
identical in both places.

Only the TEXT of the URL is analysed. Nothing is fetched from the internet:
no live SSL-certificate check, no WHOIS/domain-age lookup, no reputation lookup.
"""
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = ["login", "verify", "secure", "update", "account", "signin",
                    "confirm", "password", "banking", "wallet", "invoice", "suspend"]

# Common public URL-shortener domains (not exhaustive)
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
              "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "bl.ink", "t.ly"}

# TLDs frequently abused for throw-away sites. A heuristic only - the model decides
# how much weight (if any) this gets, based on the training data.
SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "zip", "work",
                   "support", "country", "icu", "buzz", "rest", "monster"}

IP_V4 = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
IP_HEX = re.compile(r"^0x[0-9a-f]+$", re.I)
SPECIALS = set("@?&=_%~#!$*+,;:|\\^`<>[]{}()'\"")

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "uses_https", "num_dots",
    "num_special_chars", "num_hyphens", "num_at", "num_equals", "num_question",
    "num_double_slash", "num_digits", "digit_ratio", "suspicious_word_count",
    "has_ip_address", "num_subdomains", "is_shortener", "suspicious_tld",
    "hyphen_in_domain", "domain_has_digits_and_letters", "has_punycode", "has_port",
]

MAX_URL_LEN = 2048


def normalize_url(url):
    """Strip spaces and add http:// when no scheme is typed."""
    url = str(url).strip()
    if "://" not in url:
        url = "http://" + url
    return url


def validate_url(url):
    """Return (is_valid, cleaned_url, message). Never raises."""
    try:
        if url is None or str(url).strip() == "" or str(url).strip().lower() == "nan":
            return False, "", "Please enter a URL."
        raw = str(url).strip()
        if re.search(r"\s", raw):
            return False, raw, "A URL cannot contain spaces."
        if len(raw) > MAX_URL_LEN:
            return False, raw, f"URL is longer than {MAX_URL_LEN} characters."
        cleaned = normalize_url(raw)
        p = urlparse(cleaned)
        if p.scheme.lower() not in ("http", "https"):
            return False, raw, "Only http:// and https:// URLs are supported."
        host = p.hostname or ""
        if not host:
            return False, raw, "No host name found in the URL."
        if not (IP_V4.match(host) or IP_HEX.match(host) or "." in host):
            return False, raw, "Host name looks incomplete (for example 'example.com')."
        return True, cleaned, "OK"
    except ValueError as e:      # e.g. malformed IPv6 brackets, bad port
        return False, str(url), f"Malformed URL: {e}"


def extract_features(url):
    """Return dict {feature_name: number}. Raises ValueError for an invalid URL."""
    ok, cleaned, msg = validate_url(url)
    if not ok:
        raise ValueError(msg)
    p = urlparse(cleaned)
    host = (p.hostname or "").lower()
    path = p.path or ""
    lower = cleaned.lower()
    is_ip = bool(IP_V4.match(host) or IP_HEX.match(host))
    labels = host.split(".")
    tld = labels[-1] if len(labels) > 1 else ""
    # registered domain approximated as last two labels (no public-suffix list used)
    num_sub = 0 if is_ip else max(len(labels) - 2, 0)
    main_label = labels[-2] if len(labels) >= 2 else host
    n = len(cleaned)
    digits = sum(c.isdigit() for c in cleaned)
    try:
        has_port = 1 if p.port is not None else 0
    except ValueError:
        has_port = 0
    f = {
        "url_length": n,
        "hostname_length": len(host),
        "path_length": len(path),
        "uses_https": 1 if p.scheme.lower() == "https" else 0,   # scheme only, NOT a certificate check
        "num_dots": cleaned.count("."),
        "num_special_chars": sum(c in SPECIALS for c in cleaned),
        "num_hyphens": cleaned.count("-"),
        "num_at": cleaned.count("@"),
        "num_equals": cleaned.count("="),
        "num_question": cleaned.count("?"),
        "num_double_slash": cleaned.replace("://", "", 1).count("//"),
        "num_digits": digits,
        "digit_ratio": round(digits / n, 4) if n else 0,
        "suspicious_word_count": sum(lower.count(w) for w in SUSPICIOUS_WORDS),
        "has_ip_address": 1 if is_ip else 0,
        "num_subdomains": num_sub,
        "is_shortener": 1 if host in SHORTENERS or host.removeprefix("www.") in SHORTENERS else 0,
        "suspicious_tld": 1 if tld in SUSPICIOUS_TLDS else 0,
        "hyphen_in_domain": 1 if "-" in host else 0,
        "domain_has_digits_and_letters": 1 if (not is_ip and re.search(r"\d", main_label) and re.search(r"[a-z]", main_label)) else 0,
        "has_punycode": 1 if "xn--" in host else 0,
        "has_port": has_port,
    }
    return f


def features_as_row(url):
    """Feature values in the fixed FEATURE_NAMES order (used by train and predict)."""
    f = extract_features(url)
    return [f[name] for name in FEATURE_NAMES]
