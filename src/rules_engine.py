"""Business rules engine combining ML fraud probability with 6 domain rules
into an Approve / Review / Block decision for University Fee Portal.
"""


def evaluate_transaction(row: dict, model_score: float, threshold: float = 0.5) -> dict:
    """Apply 6 business rules and combine with ML score.

    Returns dict with decision (Approve / Review / Block), score, and reasons list.
    """
    reasons = []
    block_hit = False
    review_hit = False

    # Rule 1: Duplicate challan payment (Compulsory Scenario 4)
    if bool(row.get("is_duplicate_challan", False)):
        block_hit = True
        reasons.append("R1: Duplicate challan payment detected")

    # Rule 2: Shared payer account paying for many students (Compulsory Scenario 4)
    if int(row.get("students_per_payer_acc", 1)) >= 5:
        block_hit = True
        reasons.append("R2: Payer account linked to >= 5 students")

    # Rule 3: Rapid refund requested right after payment (Compulsory Scenario 4)
    hours_to_refund = row.get("hours_to_refund", None)
    if bool(row.get("refund_requested", False)) and hours_to_refund is not None:
        try:
            if float(hours_to_refund) <= 4.0:
                review_hit = True
                reasons.append("R3: Refund requested within 4 hours of payment")
        except (TypeError, ValueError):
            pass

    # Rule 4: High-value transaction anomaly (> 55,000 PKR)
    if float(row.get("amount_pkr", 0.0)) > 55000.0:
        review_hit = True
        reasons.append("R4: Fee amount exceeds 55,000 PKR threshold")

    # Rule 5: New device combined with IP mismatch
    if bool(row.get("is_new_device", False)) and bool(row.get("ip_mismatch", False)):
        review_hit = True
        reasons.append("R5: New device login with IP location mismatch")

    # Rule 6: Velocity burst (>= 4 transactions in 24 hours)
    if int(row.get("txn_count_24h", 1)) >= 4:
        review_hit = True
        reasons.append("R6: High transaction velocity (>= 4 txns in 24h)")

    # Combine with ML model score
    if model_score >= max(0.80, threshold):
        block_hit = True
        reasons.append(f"ML: High fraud probability ({model_score:.2f})")
    elif model_score >= min(0.45, threshold * 0.85):
        review_hit = True
        reasons.append(f"ML: Elevated fraud probability ({model_score:.2f})")

    if block_hit:
        decision = "Block"
    elif review_hit:
        decision = "Review"
    else:
        decision = "Approve"
        reasons.append("No risk rules triggered")

    return {
        "decision": decision,
        "fraud_probability": round(float(model_score), 4),
        "reasons": reasons,
    }
