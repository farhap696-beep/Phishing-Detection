"""app.py - Streamlit dashboard. Run with:  streamlit run app.py
The app only LOADS the saved model; training is done separately by train_model.py."""
import os
import pandas as pd
import streamlit as st

from utils.predictor import feature_indicators, load_metrics, load_model, predict_url

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
DISCLAIMER = ("This is a **screening result** based only on the text of the URL. It is not proof that a website "
              "is safe or unsafe. No live SSL-certificate, domain-age or reputation check is performed.")

st.set_page_config(page_title="Phishing Website Detection", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.stApp {background: linear-gradient(180deg,#0b1b3a 0%,#0a1630 100%);}
section[data-testid="stSidebar"] {background:#081329; border-right:1px solid #1d3566;}
h1,h2,h3 {color:#e6edf7;}
.card {background:#12274f; border:1px solid #1d3566; border-radius:14px; padding:18px 20px; margin-bottom:12px;}
.kpi {font-size:1.9rem; font-weight:700; color:#60a5fa;}
.kpi-l {color:#9fb3d9; font-size:.85rem;}
.ok {background:#0f3d2a; border:2px solid #22c55e; border-radius:14px; padding:22px;}
.bad {background:#4a1414; border:2px solid #ef4444; border-radius:14px; padding:22px;}
.ok h2 {color:#4ade80;} .bad h2 {color:#f87171;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    try:
        return load_model(), None
    except Exception as e:          # corrupted file or feature mismatch
        return None, str(e)


bundle, model_error = get_model()
metrics = load_metrics()


def need_training():
    st.warning("No trained model found. Add a dataset to `dataset/phishing_dataset.csv` and run "
               "`python train_model.py` first (see README.md).")
    if model_error:
        st.error(model_error)


def kpi(col, value, label):
    col.markdown(f'<div class="card"><div class="kpi">{value}</div><div class="kpi-l">{label}</div></div>',
                 unsafe_allow_html=True)


def page_home():
    st.title("🛡️ Phishing Website Detection")
    st.caption("Machine-learning screening of website URLs using a Random Forest classifier")
    if not (bundle and metrics):
        need_training(); return
    m = metrics["metrics"]
    c = st.columns(4)
    kpi(c[0], f"{m['accuracy']*100:.2f}%", "Accuracy (test set)")
    kpi(c[1], f"{m['precision']*100:.2f}%", "Precision")
    kpi(c[2], f"{m['recall']*100:.2f}%", "Recall")
    kpi(c[3], f"{m['f1']*100:.2f}%", "F1 score")
    c = st.columns(3)
    kpi(c[0], f"{metrics['rows_total']:,}", "URLs used after cleaning")
    kpi(c[1], f"{metrics['rows_test']:,}", "URLs in the held-out test set")
    kpi(c[2], metrics["n_trees"], "Decision trees in the forest")
    st.info(DISCLAIMER)
    st.markdown("Use **URL Detection** in the sidebar to check a link.")


def page_detect():
    st.title("🔍 URL Detection")
    if not bundle:
        need_training(); return
    url = st.text_input("Enter a website URL", placeholder="https://example.com/login")
    if st.button("Analyze URL", type="primary"):
        with st.spinner("Analyzing URL..."):
            res = predict_url(url, bundle)
        if not res["valid"]:
            st.error(f"Cannot analyze this input: {res['message']}")
        else:
            score = res["phishing_score"]
            if res["label"] == "Phishing Website":
                st.markdown(f'<div class="bad"><h2>⚠️ Phishing Website</h2>'
                            f'The model classifies this URL as <b>phishing</b>. Do not enter passwords or payment details.</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="ok"><h2>✅ Legitimate Website</h2>'
                            f'The model classifies this URL as <b>legitimate</b>. Stay careful - this is not a guarantee.</div>',
                            unsafe_allow_html=True)
            st.write("")
            st.markdown("**Model phishing score**")
            st.progress(min(max(score, 0.0), 1.0))
            st.caption(f"{score*100:.1f}% of the trees voted 'phishing'. This is the model's own estimate from the URL "
                       "text, not a calibrated probability or a guarantee of correctness.")
            st.subheader("URL security feature analysis")
            rows = [{"Feature": n, "Value": str(v), "Looks normal": "✅" if ok else "⚠️", "Note": note}
                    for n, v, ok, note in feature_indicators(res["features"])]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("The ✅/⚠️ column is a simple rule of thumb for readability; the verdict above comes from the trained model.")
    st.info(DISCLAIMER)


def page_how():
    st.title("⚙️ How It Works")
    steps = [("1. Input URL", "You type a website address."),
             ("2. Validation", "Empty, malformed or unsupported inputs are rejected with a message."),
             ("3. Feature extraction", "22 numeric features are measured from the URL text (length, dots, hyphens, "
                                       "special characters, suspicious words, IP address, sub-domains, shorteners, TLD...)."),
             ("4. Random Forest", "Many decision trees each vote 'phishing' or 'legitimate'."),
             ("5. Result", "The majority vote is shown with the share of trees that voted phishing.")]
    for t, d in steps:
        st.markdown(f'<div class="card"><b>{t}</b><br>{d}</div>', unsafe_allow_html=True)
    st.markdown("The same `feature_extraction.py` module is used for training and for prediction, so both always "
                "measure features identically. The page itself is never opened.")
    st.info(DISCLAIMER)


def page_perf():
    st.title("📊 Model Performance")
    if not metrics:
        need_training(); return
    m = metrics["metrics"]
    st.caption(f"Computed from predictions on {metrics['rows_test']:,} held-out test URLs "
               f"(dataset file: {metrics['dataset_file']}, trained {metrics['trained_at']}).")
    c = st.columns(4)
    for col, k, n in zip(c, ("accuracy", "precision", "recall", "f1"), ("Accuracy", "Precision", "Recall", "F1 Score")):
        kpi(col, f"{m[k]:.4f}", n)
    c1, c2 = st.columns(2)
    for col, f, cap in ((c1, "confusion_matrix.png", "Confusion matrix"), (c2, "model_metrics.png", "Metrics chart")):
        p = os.path.join(OUT, f)
        if os.path.exists(p): col.image(p, caption=cap)
    st.subheader("Classification report")
    st.code(metrics["classification_report_text"])
    p = os.path.join(OUT, "feature_importance.png")
    if os.path.exists(p):
        st.subheader("Feature importance"); st.image(p, width=600)
    st.warning("Results show how the model performs on this dataset's test split. Performance on brand-new "
               "phishing sites or other datasets can be lower.")


def page_about():
    st.title("ℹ️ About Project")
    st.markdown("""
**Phishing Website Detection Using Machine Learning** - B.Tech mini project.

**Problem:** phishing sites imitate trusted sites to steal passwords and money, and new ones appear every day.
**Approach:** a Random Forest classifier trained on a labelled URL dataset predicts *phishing* or *legitimate* from the URL text alone.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib, Streamlit.

**Limitations**
- Only URL text is analysed; page content, certificates, domain age and reputation are not checked.
- Accuracy depends on the training dataset and may drop on new attack styles.
- Results are screening hints, never proof of safety.
""")


PAGES = {"🏠 Home Dashboard": page_home, "🔍 URL Detection": page_detect, "⚙️ How It Works": page_how,
         "📊 Model Performance": page_perf, "ℹ️ About Project": page_about}
st.sidebar.markdown("## 🛡️ PhishGuard ML")
choice = st.sidebar.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
st.sidebar.caption("Random Forest URL screening")
PAGES[choice]()
