"""Unit tests for DS-505 University Fee Portal Fraud Detection System."""
import os
import sys
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from data_generator import generate_fee_portal_data
from rules_engine import evaluate_transaction
from stats_eval import wilson_ci, prevalence_table


def test_data_generator_schema_and_fraud_rate():
    df = generate_fee_portal_data(n_transactions=2000, n_students=150, seed=42)
    assert len(df) == 2000
    assert df["student_id"].nunique() <= 150
    assert 0.01 <= df["is_fraud"].mean() <= 0.03


def test_rule1_duplicate_challan_blocks():
    row = {"is_duplicate_challan": True, "students_per_payer_acc": 1, "amount_pkr": 20000}
    res = evaluate_transaction(row, model_score=0.10)
    assert res["decision"] == "Block"
    assert any("R1:" in r for r in res["reasons"])


def test_rule2_shared_payer_account_blocks():
    row = {"is_duplicate_challan": False, "students_per_payer_acc": 7, "amount_pkr": 20000}
    res = evaluate_transaction(row, model_score=0.10)
    assert res["decision"] == "Block"
    assert any("R2:" in r for r in res["reasons"])


def test_rule3_rapid_refund_triggers_review():
    row = {
        "is_duplicate_challan": False,
        "students_per_payer_acc": 1,
        "refund_requested": True,
        "hours_to_refund": 1.5,
        "amount_pkr": 20000,
    }
    res = evaluate_transaction(row, model_score=0.10)
    assert res["decision"] == "Review"
    assert any("R3:" in r for r in res["reasons"])


def test_genuine_transaction_approves():
    row = {
        "is_duplicate_challan": False,
        "students_per_payer_acc": 1,
        "refund_requested": False,
        "amount_pkr": 18000,
        "is_new_device": False,
        "ip_mismatch": False,
        "txn_count_24h": 1,
    }
    res = evaluate_transaction(row, model_score=0.05)
    assert res["decision"] == "Approve"


def test_wilson_ci_and_prevalence_table():
    p, low, high = wilson_ci(80, 100)
    assert 0.0 <= low < p < high <= 1.0
    prev_df = prevalence_table(0.90, 0.98)
    assert len(prev_df) == 5
    assert "PPV (Precision)" in prev_df.columns
