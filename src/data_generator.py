"""Seeded synthetic data generator for University Fee Portal fraud detection.
Follows DS-505 Scenario 4 compulsory fraud patterns.
"""
import os
import numpy as np
import pandas as pd

RANDOM_SEED = 42


def generate_fee_portal_data(
    n_transactions: int = 25000,
    n_students: int = 1200,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a reproducible University Fee Portal transaction dataset."""
    rng = np.random.default_rng(seed)

    student_ids = [f"STU-{i:04d}" for i in range(1, n_students + 1)]
    departments = ["CS", "IT", "Data Science", "Agronomy", "Business", "Biotech"]
    fee_types = ["Tuition", "Hostel", "Exam", "Library", "Lab", "Transport"]
    channels = ["MobileApp", "WebPortal", "BankChallan", "Card"]
    banks = ["HBL", "UBL", "MCB", "Meezan", "Allied", "NBP"]

    # Base timestamps over 180 days
    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    random_seconds = rng.integers(0, 180 * 86400, size=n_transactions)
    timestamps = start_ts + pd.to_timedelta(random_seconds, unit="s")

    chosen_students = rng.choice(student_ids, size=n_transactions)
    chosen_depts = rng.choice(departments, size=n_transactions)
    chosen_fees = rng.choice(fee_types, size=n_transactions, p=[0.45, 0.15, 0.15, 0.05, 0.10, 0.10])
    chosen_channels = rng.choice(channels, size=n_transactions, p=[0.40, 0.30, 0.15, 0.15])
    chosen_banks = rng.choice(banks, size=n_transactions)

    # Fee base amounts by fee type
    fee_amount_map = {
        "Tuition": (35000, 7500),
        "Hostel": (18000, 3000),
        "Exam": (4500, 1200),
        "Library": (1500, 400),
        "Lab": (6000, 1500),
        "Transport": (8000, 2000),
    }
    amounts = np.array([
        max(500.0, float(rng.normal(*fee_amount_map[ft]))) for ft in chosen_fees
    ])

    challan_ids = [f"CHL-{i:06d}" for i in range(1, n_transactions + 1)]
    payer_accounts = [f"ACC-{rng.integers(10000, 99999)}" for _ in range(n_transactions)]

    # Behavioral features
    is_duplicate_challan = np.zeros(n_transactions, dtype=bool)
    students_per_payer_acc = np.ones(n_transactions, dtype=int)
    refund_requested = np.zeros(n_transactions, dtype=bool)
    hours_to_refund = np.full(n_transactions, np.nan)
    is_new_device = rng.random(n_transactions) < 0.08
    txn_count_24h = rng.poisson(1.1, size=n_transactions) + 1
    ip_mismatch = rng.random(n_transactions) < 0.05
    is_fraud = np.zeros(n_transactions, dtype=int)
    fraud_pattern = np.full(n_transactions, "None", dtype=object)

    # Inject 2.2% fraud (~550 rows) across 3 compulsory patterns + subtle overlap
    n_fraud_total = int(n_transactions * 0.022)
    fraud_indices = rng.choice(n_transactions, size=n_fraud_total, replace=False)

    # Pattern 1: Duplicate challan payment (35%)
    p1_end = int(n_fraud_total * 0.35)
    for idx in fraud_indices[:p1_end]:
        is_duplicate_challan[idx] = True
        challan_ids[idx] = challan_ids[max(0, idx - rng.integers(1, 50))]
        txn_count_24h[idx] = int(rng.integers(3, 8))
        is_fraud[idx] = 1
        fraud_pattern[idx] = "Duplicate_Challan"

    # Pattern 2: Many students paid through one account (35%)
    p2_end = int(n_fraud_total * 0.70)
    shared_pool = ["ACC-99901", "ACC-99902", "ACC-99903", "ACC-99904"]
    for idx in fraud_indices[p1_end:p2_end]:
        payer_accounts[idx] = str(rng.choice(shared_pool))
        students_per_payer_acc[idx] = int(rng.integers(5, 22))
        ip_mismatch[idx] = rng.random() < 0.75
        is_new_device[idx] = rng.random() < 0.65
        is_fraud[idx] = 1
        fraud_pattern[idx] = "Shared_Payer_Account"

    # Pattern 3: Refund requested right after payment (20%)
    p3_end = int(n_fraud_total * 0.90)
    for idx in fraud_indices[p2_end:p3_end]:
        refund_requested[idx] = True
        hours_to_refund[idx] = round(float(rng.uniform(0.1, 4.0)), 2)
        amounts[idx] = round(float(amounts[idx] * rng.uniform(1.3, 2.2)), 2)
        is_fraud[idx] = 1
        fraud_pattern[idx] = "Rapid_Refund"

    # Pattern 4: Hard-to-catch normal-looking fraud (10%)
    for idx in fraud_indices[p3_end:]:
        is_new_device[idx] = rng.random() < 0.30
        is_fraud[idx] = 1
        fraud_pattern[idx] = "Stealth_Fraud"

    # Noise: Suspicious-looking genuine transactions (so task is realistic)
    genuine_idx = np.where(is_fraud == 0)[0]
    noisy_genuine = rng.choice(genuine_idx, size=int(len(genuine_idx) * 0.015), replace=False)
    for idx in noisy_genuine:
        if rng.random() < 0.5:
            students_per_payer_acc[idx] = int(rng.integers(2, 5))  # siblings paying together
        else:
            refund_requested[idx] = True
            hours_to_refund[idx] = round(float(rng.uniform(6.0, 72.0)), 2)

    df = pd.DataFrame({
        "transaction_id": [f"TXN-{i:06d}" for i in range(1, n_transactions + 1)],
        "timestamp": timestamps,
        "student_id": chosen_students,
        "department": chosen_depts,
        "fee_type": chosen_fees,
        "channel": chosen_channels,
        "bank": chosen_banks,
        "challan_id": challan_ids,
        "payer_account": payer_accounts,
        "amount_pkr": np.round(amounts, 2),
        "is_duplicate_challan": is_duplicate_challan,
        "students_per_payer_acc": students_per_payer_acc,
        "refund_requested": refund_requested,
        "hours_to_refund": hours_to_refund,
        "is_new_device": is_new_device,
        "ip_mismatch": ip_mismatch,
        "txn_count_24h": txn_count_24h,
        "fraud_pattern": fraud_pattern,
        "is_fraud": is_fraud,
    })

    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    full_df = generate_fee_portal_data()
    full_path = os.path.join(raw_dir, "university_fee_transactions_full.csv")
    sample_path = os.path.join(raw_dir, "university_fee_sample.csv")

    full_df.to_csv(full_path, index=False)
    full_df.sample(n=500, random_state=RANDOM_SEED).to_csv(sample_path, index=False)

    print(f"Full dataset saved: {full_path} -> shape={full_df.shape}")
    print(f"Sample dataset saved: {sample_path} -> shape=(500, {full_df.shape[1]})")
    print(f"Fraud rate: {full_df['is_fraud'].mean() * 100:.2f}% ({full_df['is_fraud'].sum()} fraud cases)")
    print("Fraud patterns:\n", full_df["fraud_pattern"].value_counts())
