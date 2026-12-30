"""DS-505 University Fee Portal Fraud Detection Dashboard (Streamlit).
Strict 60-30-10 Color Theme:
  60% Pearl White #FAF7F2 (text/highlights/light contrast)
  30% Deep Plum   #4A1942 (sidebar, headings, cards)
  10% Amber Yellow #F2A900 (buttons, accents)
Includes mandatory micro-interactions:
  1. Toggle Squash (elastic switch)
  2. Hold to Confirm (progress ring before high-risk Block action)
  3. Magnetic Button (primary button gently pulled toward cursor)
"""
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from pipeline import add_time_features
from rules_engine import evaluate_transaction

st.set_page_config(
    page_title="DS-505 Fee Portal Fraud Guard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS (Dark-Premium Glassmorphism + 60-30-10 Palette + Animations)
st.markdown("""
<style>
  @keyframes fadeInUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .stApp {
    background: linear-gradient(135deg, #FAF7F2 0%, #F1E9F0 100%);
    color: #2A0D25;
  }
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #4A1942 0%, #2B0D26 100%);
    color: #FAF7F2;
  }
  section[data-testid="stSidebar"] * { color: #FAF7F2 !important; }
  .glass-card {
    background: rgba(74, 25, 66, 0.92);
    backdrop-filter: blur(12px);
    border-radius: 16px;
    padding: 20px;
    color: #FAF7F2;
    border: 1px solid rgba(242, 169, 0, 0.35);
    box-shadow: 0 10px 28px rgba(74, 25, 66, 0.22);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    animation: fadeInUp 0.5s ease-out;
    margin-bottom: 16px;
  }
  .glass-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 36px rgba(74, 25, 66, 0.32);
  }
  .kpi-val {
    font-size: 2rem;
    font-weight: 800;
    color: #F2A900;
    margin: 4px 0;
  }
  .kpi-lbl {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #FAF7F2;
    opacity: 0.9;
  }
  .hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    color: #4A1942;
    margin-bottom: 4px;
    animation: fadeInUp 0.4s ease-out;
  }
  .badge-approve { background:#1E7F4F; color:#FAF7F2; padding:6px 14px; border-radius:20px; font-weight:700; }
  .badge-review  { background:#F2A900; color:#2B0D26; padding:6px 14px; border-radius:20px; font-weight:700; }
  .badge-block   { background:#B00020; color:#FAF7F2; padding:6px 14px; border-radius:20px; font-weight:700; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "models", "best_fraud_model.joblib"))
    with open(os.path.join(BASE_DIR, "models", "model_metadata.json"), "r") as f:
        meta = json.load(f)
    comp_df = pd.read_csv(os.path.join(BASE_DIR, "reports", "model_comparison.csv"))
    prev_df = pd.read_csv(os.path.join(BASE_DIR, "reports", "prevalence_analysis.csv"))
    sample_df = pd.read_csv(os.path.join(BASE_DIR, "data", "raw", "university_fee_sample.csv"))
    return model, meta, comp_df, prev_df, sample_df


model, meta, comp_df, prev_df, sample_df = load_artifacts()

# Sidebar Navigation
st.sidebar.markdown("## 🛡️ DS-505 Fraud Guard")
st.sidebar.caption("University Fee Portal • MNS-UAM")
page = st.sidebar.radio(
    "Navigate",
    ["1. Live Transaction Checker", "2. Analytics Dashboard", "3. Model & Report Insights"],
)

# ------------------------------------------------------------------
# PAGE 1: LIVE TRANSACTION CHECKER (+ 3 MANDATORY MICRO-INTERACTIONS)
# ------------------------------------------------------------------
if page == "1. Live Transaction Checker":
    st.markdown('<div class="hero-title">Live University Fee Transaction Checker</div>', unsafe_allow_html=True)
    st.write("Enter a transaction below to evaluate fraud probability, triggered rules, and final **Approve / Review / Block** decision.")

    with st.form("txn_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            amount_pkr = st.number_input("Amount (PKR)", min_value=500.0, max_value=200000.0, value=35000.0, step=500.0)
            fee_type = st.selectbox("Fee Type", ["Tuition", "Hostel", "Exam", "Library", "Lab", "Transport"])
            department = st.selectbox("Department", ["CS", "IT", "Data Science", "Agronomy", "Business", "Biotech"])
        with c2:
            channel = st.selectbox("Channel", ["MobileApp", "WebPortal", "BankChallan", "Card"])
            bank = st.selectbox("Bank", ["HBL", "UBL", "MCB", "Meezan", "Allied", "NBP"])
            students_per_payer_acc = st.number_input("Students Paid via Same Account", min_value=1, max_value=30, value=1)
        with c3:
            txn_count_24h = st.number_input("Txns in Last 24h", min_value=1, max_value=20, value=1)
            hours_to_refund = st.number_input("Hours to Refund (0 if none)", min_value=0.0, max_value=120.0, value=0.0)
            is_duplicate_challan = st.checkbox("Duplicate Challan Payment?")
            refund_requested = st.checkbox("Refund Requested?")
            is_new_device = st.checkbox("New Device Login?")
            ip_mismatch = st.checkbox("IP Location Mismatch?")
        submitted = st.form_submit_button("Check Transaction Risk")

    if submitted:
        row = {
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "department": department,
            "fee_type": fee_type,
            "channel": channel,
            "bank": bank,
            "amount_pkr": amount_pkr,
            "is_duplicate_challan": is_duplicate_challan,
            "students_per_payer_acc": students_per_payer_acc,
            "refund_requested": refund_requested,
            "hours_to_refund": hours_to_refund if refund_requested else np.nan,
            "is_new_device": is_new_device,
            "ip_mismatch": ip_mismatch,
            "txn_count_24h": txn_count_24h,
        }
        feat_df = add_time_features(pd.DataFrame([row]))[meta["feature_cols"]]
        prob = float(model.predict_proba(feat_df)[0, 1])
        res = evaluate_transaction(row, prob, threshold=float(meta["best_threshold"]))

        dec = res["decision"]
        badge_cls = "badge-approve" if dec == "Approve" else ("badge-review" if dec == "Review" else "badge-block")
        st.markdown(f"""
        <div class="glass-card">
          <div class="kpi-lbl">Final Decision</div>
          <div style="margin:10px 0;"><span class="{badge_cls}">{dec.upper()}</span></div>
          <div class="kpi-val">{res["fraud_probability"]*100:.2f}% Fraud Probability</div>
          <div style="margin-top:8px;"><b>Triggered Reasons:</b> {" | ".join(res["reasons"])}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Interactive Controls (Mandatory Micro-Interactions)")
    components.html("""
    <style>
      .mi-wrap { display:flex; gap:24px; flex-wrap:wrap; font-family:sans-serif; padding:12px 0; }
      .mi-box {
        background:#4A1942; color:#FAF7F2; padding:18px 22px; border-radius:14px;
        border:1px solid rgba(242,169,0,0.45); flex:1; min-width:220px; text-align:center;
      }
      .mi-title { font-size:13px; letter-spacing:1px; text-transform:uppercase; color:#F2A900; margin-bottom:12px; font-weight:700; }
      /* 1. Toggle Squash */
      .squash-toggle { width:72px; height:34px; background:#2B0D26; border-radius:20px; position:relative; cursor:pointer; margin:0 auto; border:2px solid #F2A900; transition:background 0.25s; }
      .squash-knob { width:26px; height:26px; background:#F2A900; border-radius:50%; position:absolute; top:2px; left:3px; transition:transform 0.35s cubic-bezier(.68,-0.55,.27,1.55); }
      .squash-toggle.on { background:#F2A900; }
      .squash-toggle.on .squash-knob { background:#4A1942; transform:translateX(36px) scaleX(1.25) scaleY(0.8); }
      /* 2. Hold to Confirm */
      .hold-btn { position:relative; width:190px; height:48px; border:none; border-radius:24px; background:#B00020; color:#FAF7F2; font-weight:700; cursor:pointer; overflow:hidden; }
      .hold-fill { position:absolute; left:0; top:0; height:100%; width:0%; background:#F2A900; opacity:0.45; transition:width 0.05s linear; }
      .hold-label { position:relative; z-index:2; }
      /* 3. Magnetic Button */
      .mag-btn { padding:13px 26px; border:none; border-radius:24px; background:#F2A900; color:#2B0D26; font-weight:800; cursor:pointer; transition:transform 0.15s ease-out; }
    </style>
    <div class="mi-wrap">
      <div class="mi-box">
        <div class="mi-title">1. Toggle Squash (Strict Mode)</div>
        <div class="squash-toggle" id="sqToggle" onclick="toggleSquash()"><div class="squash-knob"></div></div>
        <div id="sqStatus" style="margin-top:8px;font-size:12px;">Status: Standard Rules</div>
      </div>
      <div class="mi-box">
        <div class="mi-title">2. Hold to Confirm (Block Card)</div>
        <button class="hold-btn" id="holdBtn"><div class="hold-fill" id="holdFill"></div><span class="hold-label" id="holdLbl">Hold 1.5s to Block</span></button>
      </div>
      <div class="mi-box">
        <div class="mi-title">3. Magnetic Button (Export)</div>
        <button class="mag-btn" id="magBtn">Download Audit CSV</button>
      </div>
    </div>
    <script>
      function toggleSquash() {
        const t = document.getElementById('sqToggle');
        const s = document.getElementById('sqStatus');
        t.classList.toggle('on');
        s.textContent = t.classList.contains('on') ? 'Status: Strict Blocking ON' : 'Status: Standard Rules';
      }
      let holdTimer = null, prog = 0;
      const hb = document.getElementById('holdBtn'), hf = document.getElementById('holdFill'), hl = document.getElementById('holdLbl');
      hb.addEventListener('mousedown', () => {
        prog = 0;
        holdTimer = setInterval(() => {
          prog += 5;
          hf.style.width = Math.min(prog, 100) + '%';
          if (prog >= 100) { clearInterval(holdTimer); hl.textContent = 'Card Blocked ✓'; }
        }, 75);
      });
      ['mouseup','mouseleave'].forEach(ev => hb.addEventListener(ev, () => {
        clearInterval(holdTimer);
        if (prog < 100) { prog = 0; hf.style.width = '0%'; }
      }));
      const mb = document.getElementById('magBtn');
      mb.addEventListener('mousemove', e => {
        const r = mb.getBoundingClientRect();
        const x = (e.clientX - r.left - r.width/2) * 0.28;
        const y = (e.clientY - r.top - r.height/2) * 0.28;
        mb.style.transform = `translate(${x}px, ${y}px)`;
      });
      mb.addEventListener('mouseleave', () => { mb.style.transform = 'translate(0px, 0px)'; });
    </script>
    """, height=165)

# ------------------------------------------------------------------
# PAGE 2: ANALYTICS DASHBOARD
# ------------------------------------------------------------------
elif page == "2. Analytics Dashboard":
    st.markdown('<div class="hero-title">Fraud Analytics Dashboard</div>', unsafe_allow_html=True)
    rep = meta["diagnostic_report"]

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("Best Model", meta["best_model"]),
        ("ROC-AUC", f"{rep['ROC_AUC'][0]:.4f}"),
        ("PR-AUC", f"{rep['PR_AUC']:.4f}"),
        ("Cohen's Kappa", f"{rep['Cohen_Kappa']:.4f}"),
    ]
    for col, (lbl, val) in zip([k1, k2, k3, k4], kpis):
        col.markdown(f'<div class="glass-card"><div class="kpi-lbl">{lbl}</div><div class="kpi-val">{val}</div></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        cm = [[rep["TN"], rep["FP"]], [rep["FN"], rep["TP"]]]
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Pred Genuine", "Pred Fraud"], y=["Actual Genuine", "Actual Fraud"],
            color_continuous_scale=["#FAF7F2", "#4A1942", "#F2A900"],
            title="Confusion Matrix (Held-Out Test Set)",
        )
        fig_cm.update_layout(paper_bgcolor="#FAF7F2", plot_bgcolor="#FAF7F2")
        st.plotly_chart(fig_cm, use_container_width=True)
    with c2:
        fig_prev = go.Figure()
        fig_prev.add_trace(go.Scatter(x=prev_df["Prevalence"], y=prev_df["PPV (Precision)"], mode="lines+markers", name="PPV (Precision)", line=dict(color="#4A1942", width=3)))
        fig_prev.add_trace(go.Scatter(x=prev_df["Prevalence"], y=prev_df["NPV"], mode="lines+markers", name="NPV", line=dict(color="#F2A900", width=3)))
        fig_prev.update_layout(title="Prevalence Impact on PPV & NPV (1% to 50%)", paper_bgcolor="#FAF7F2", plot_bgcolor="#FAF7F2")
        st.plotly_chart(fig_prev, use_container_width=True)

    st.subheader("Sample Dataset Preview (500 Rows)")
    st.dataframe(sample_df.head(20), use_container_width=True)

# ------------------------------------------------------------------
# PAGE 3: MODEL & REPORT INSIGHTS
# ------------------------------------------------------------------
else:
    st.markdown('<div class="hero-title">Model Comparison & Diagnostic Evaluation</div>', unsafe_allow_html=True)
    st.subheader("All 5 Models (Held-Out Test Set)")
    st.dataframe(comp_df, use_container_width=True)

    rep = meta["diagnostic_report"]
    st.subheader("Best Model — Wilson 95% Confidence Intervals")
    ci_rows = []
    for k in ["Sensitivity", "Specificity", "PPV", "NPV", "ROC_AUC"]:
        val, lo, hi = rep[k]
        ci_rows.append({"Metric": k, "Estimate": round(val, 4), "95% CI Lower": round(lo, 4), "95% CI Upper": round(hi, 4)})
    st.dataframe(pd.DataFrame(ci_rows), use_container_width=True)

    st.subheader("Prevalence Analysis Table (1% – 50%)")
    st.dataframe(prev_df, use_container_width=True)

    st.markdown(f"""
    <div class="glass-card">
      <div class="kpi-lbl">Hypothesis Test & Study Caveats</div>
      <p><b>Chi-Square Statistic:</b> {rep['Chi2']:.2f} | <b>p-value:</b> {rep['p_value']:.2e} (Significant association between model prediction and true fraud status).</p>
      <p><b>Spectrum Bias:</b> Synthetic data covers typical and extreme fee fraud patterns; real-world university portals may contain subtler emerging patterns.</p>
      <p><b>Imperfect Reference Standard:</b> Confirmed chargebacks/investigations may miss undetected stealth fraud (false negatives in ground truth).</p>
    </div>
    """, unsafe_allow_html=True)
