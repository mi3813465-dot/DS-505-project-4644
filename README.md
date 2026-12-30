# DS-505 University Fee Portal Fraud Detection System

**Author:** Irfan Ali (mi3813465-dot)
**Course:** DS-505 Data Mining - MNS University of Agriculture, Multan
**Scenario:** Scenario 4 - University Fee Portal

## Features
- Seeded synthetic dataset (25,000 transactions, 1,200 students, 2.2% fraud rate).
- Compulsory fraud patterns: duplicate challan, shared payer account, rapid refund.
- Diagnostic evaluation: Sensitivity, Specificity, PPV, NPV (Wilson 95% CIs), ROC-AUC, Cohen's Kappa.
- 5 Models: Baseline, Logistic Regression, Random Forest, XGBoost, Isolation Forest.
- 6 Business Rules + Approve / Review / Block engine.
- CLI batch scorer (src/predict.py) and 6 pytest unit tests.
- 3-Page Streamlit Dashboard (60-30-10 Pearl/Plum/Amber theme + 3 micro-interactions).

## Quick Start (Windows 11)
git clone https://github.com/mi3813465-dot/DS-505-project-Irfan-Ali.git
cd DS-505-project-Irfan-Ali
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py

Or double-click launch_dashboard.bat.
