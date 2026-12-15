"""utils/preprocessing.py - load, clean and convert the labelled dataset."""
import pandas as pd
from feature_extraction import FEATURE_NAMES, features_as_row, validate_url

URL_COLUMNS = ["url", "urls", "link", "website"]
LABEL_COLUMNS = ["label", "labels", "status", "result", "class", "type"]
PHISH_WORDS = {"phishing", "phish", "bad", "malicious", "malware"}
LEGIT_WORDS = {"legitimate", "legit", "good", "benign", "safe"}


def _find_column(df, candidates, explicit=None):
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Column '{explicit}' not found. Columns: {list(df.columns)}")
        return explicit
    lowered = {c.lower().strip(): c for c in df.columns}
    for c in candidates:
        if c in lowered:
            return lowered[c]
    raise ValueError(f"Could not find a column among {candidates}. Columns: {list(df.columns)}. "
                     "Use --url-col / --label-col.")


def normalize_labels(series, phishing_value=1):
    """Map labels to 1 = phishing, 0 = legitimate. Unknown -> NaN.
    Text labels (phishing/bad..., legitimate/good...) are recognised automatically.
    Numeric labels differ between datasets, so `phishing_value` says which number
    means phishing; the other number (0 or 1) is treated as legitimate."""
    out = []
    for v in series:
        s = str(v).strip().lower()
        if s in PHISH_WORDS:
            out.append(1)
        elif s in LEGIT_WORDS:
            out.append(0)
        else:
            try:
                num = float(s)
                if num == float(phishing_value):
                    out.append(1)
                elif num in (0.0, 1.0):
                    out.append(0)
                else:
                    out.append(None)
            except ValueError:
                out.append(None)
    return pd.Series(out, index=series.index, dtype="float")


def load_and_clean(path, url_col=None, label_col=None, phishing_value=1, log=print):
    """Return a clean DataFrame with columns url, label (1 phishing / 0 legitimate)."""
    df = pd.read_csv(path, low_memory=False)
    uc = _find_column(df, URL_COLUMNS, url_col)
    lc = _find_column(df, LABEL_COLUMNS, label_col)
    df = df[[uc, lc]].rename(columns={uc: "url", lc: "label"})
    log(f"Rows read: {len(df)}")
    df = df.dropna()
    df["url"] = df["url"].astype(str).str.strip()
    df["label"] = normalize_labels(df["label"], phishing_value)
    before = len(df)
    df = df.dropna(subset=["label"])
    log(f"Dropped {before - len(df)} rows with unrecognised labels")
    before = len(df)
    df = df[[validate_url(u)[0] for u in df["url"]]]
    log(f"Dropped {before - len(df)} rows with invalid URLs")
    before = len(df)
    df = df.drop_duplicates(subset="url")
    log(f"Dropped {before - len(df)} duplicate URLs")
    # same URL with conflicting labels is unreliable -> remove entirely
    conflict = df.groupby("url")["label"].nunique()
    df = df[~df["url"].isin(conflict[conflict > 1].index)]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def build_feature_matrix(urls):
    """Apply the shared feature extractor to every URL."""
    rows = [features_as_row(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
