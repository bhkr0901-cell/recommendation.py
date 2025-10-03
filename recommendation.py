# app.py
# MedTech Platform Selection with sliders and tabulated outputs for WSM, AHP, and TOPSIS

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="MedTech Platform Selection: WSM, AHP, TOPSIS", layout="wide")

# ---------------------------
# Fixed criteria and platforms
# ---------------------------
CRITERIA = ["Accuracy", "Scalability", "Cost-effectiveness", "Regulatory Compliance"]
PLATFORMS = ["Platform A", "Platform B", "Platform C"]

# Default values from the example prompt (can be changed via sliders)
default_weights = {
    "Accuracy": 0.40,
    "Scalability": 0.25,
    "Cost-effectiveness": 0.20,
    "Regulatory Compliance": 0.15,
}
default_scores = {
    "Platform A": {"Accuracy": 9, "Scalability": 8, "Cost-effectiveness": 6, "Regulatory Compliance": 7},
    "Platform B": {"Accuracy": 7, "Scalability": 6, "Cost-effectiveness": 9, "Regulatory Compliance": 8},
    "Platform C": {"Accuracy": 8, "Scalability": 7, "Cost-effectiveness": 7, "Regulatory Compliance": 9},
}

# ---------------------------
# Sidebar: weight sliders
# ---------------------------
st.sidebar.header("Weights")
st.sidebar.caption("Set criterion weights and optionally normalize to sum to 1.0.")
normalize_w = st.sidebar.checkbox("Normalize weights to sum 1.0", value=True)

weight_values = {}
for c in CRITERIA:
    weight_values[c] = st.sidebar.slider(
        f"Weight — {c}",
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        value=float(default_weights[c]),
        help="Relative importance of the criterion"
    )

# Normalize if selected
w = np.array([weight_values[c] for c in CRITERIA], dtype=float)
w_sum = w.sum()
if normalize_w and w_sum > 0:
    w = w / w_sum
weight_values = {c: float(w[i]) for i, c in enumerate(CRITERIA)}
st.sidebar.write(f"Weight sum: {w.sum():.3f}")

# ---------------------------
# Main: score sliders
# ---------------------------
st.title("Three-Method Decision Support: WSM, AHP, TOPSIS")

st.subheader("Scores by platform")
cols = st.columns(3)
score_inputs = {}
for idx, p in enumerate(PLATFORMS):
    with cols[idx]:
        st.markdown(f"#### {p}")
        score_inputs[p] = {}
        for c in CRITERIA:
            score_inputs[p][c] = st.slider(
                f"{p} — {c}",
                min_value=0.0,
                max_value=10.0,
                step=0.1,
                value=float(default_scores[p][c]),
                key=f"{p}_{c}"
            )

# Build decision matrix
X = pd.DataFrame(score_inputs).T[CRITERIA].astype(float)
# After: X = pd.DataFrame(score_inputs).T[CRITERIA].astype(float)
X.index.name = "Platform"
X.columns.name = "Criterion"
weights_series = pd.Series(weight_values)

# Utility: ranking
def rank_descending(series: pd.Series) -> pd.Series:
    # Dense rank, highest value rank=1
    return series.rank(ascending=False, method="min").astype(int)

# ---------------------------
# WSM
# ---------------------------
def wsm(X: pd.DataFrame, w: pd.Series):
    contributions = X.multiply(w.values, axis=1)  # elementwise score * weight
    total = contributions.sum(axis=1)
    rank = rank_descending(total)
    # Long-form detail table with repeated total and rank
    detail = (
        X.stack().rename("Score")
        .reset_index().rename(columns={"level_0": "Platform", "level_1": "Criterion"})
    )
    detail["Weight"] = detail["Criterion"].map(w.to_dict())
    detail["Contribution"] = detail["Score"] * detail["Weight"]
    detail["Weighted Sum/Score"] = detail["Platform"].map(total.to_dict())
    detail["Rank"] = detail["Platform"].map(rank.to_dict())
    detail.insert(0, "Method", "WSM")
    return total, rank, detail

# ---------------------------
# AHP (rating-based)
# - Convert raw scores to local priorities per criterion by column normalization
# - Global priority = sum_j (w_j * local_priority_ij)
# ---------------------------
def ahp_rating(X: pd.DataFrame, w: pd.Series):
    col_sums = X.sum(axis=0).replace(0, np.nan)
    local = X.divide(col_sums, axis=1).fillna(0.0)  # local priorities per criterion
    contributions = local.multiply(w.values, axis=1)
    global_priority = contributions.sum(axis=1)
    rank = rank_descending(global_priority)
    detail = (
        local.stack().rename("Score")  # here Score = local priority in [0,1]
        .reset_index().rename(columns={"level_0": "Platform", "level_1": "Criterion"})
    )
    detail["Weight"] = detail["Criterion"].map(w.to_dict())
    detail["Contribution"] = detail["Score"] * detail["Weight"]
    detail["Weighted Sum/Score"] = detail["Platform"].map(global_priority.to_dict())
    detail["Rank"] = detail["Platform"].map(rank.to_dict())
    detail.insert(0, "Method", "AHP")
    return global_priority, rank, detail

# ---------------------------
# TOPSIS (all-benefit criteria)
# ---------------------------
def topsis(X: pd.DataFrame, w: pd.Series):
    # Vector normalization
    vnorm = np.sqrt((X**2).sum(axis=0)).replace(0, np.nan)
    R = X.divide(vnorm, axis=1).fillna(0.0)
    V = R.multiply(w.values, axis=1)

    ideal_best = V.max(axis=0)
    ideal_worst = V.min(axis=0)
    D_plus = np.sqrt(((V - ideal_best)**2).sum(axis=1))
    D_minus = np.sqrt(((V - ideal_worst)**2).sum(axis=1))
    closeness = (D_minus / (D_plus + D_minus).replace(0, np.nan)).fillna(0.0)
    rank = closeness.rank(ascending=False, method="min").astype(int)

    # Detail table
    detail = (
        X.stack().rename("Score")
        .reset_index()  # relies on X.index.name / X.columns.name
    )
    # Ensure correct names even if axis names were missing
    detail = detail.rename(columns={"level_0":"Platform","level_1":"Criterion"})

    detail["Weight"] = detail["Criterion"].map(w.to_dict())

    V_long = (
        V.stack().rename("Contribution").reset_index()
        .rename(columns={"level_0":"Platform","level_1":"Criterion"})
    )

    detail = detail.merge(V_long, on=["Platform","Criterion"], how="left")
    detail["Weighted Sum/Score"] = detail["Platform"].map(closeness.to_dict())
    detail["Rank"] = detail["Platform"].map(rank.to_dict())
    detail.insert(0, "Method", "TOPSIS")
    return closeness, rank, detail


# Compute all methods
wsm_score, wsm_rank, wsm_detail = wsm(X, weights_series)
ahp_score, ahp_rank, ahp_detail = ahp_rating(X, weights_series)
tps_score, tps_rank, tps_detail = topsis(X, weights_series)

# ---------------------------
# Display: method tables
# ---------------------------
def show_method(name: str, detail: pd.DataFrame, score: pd.Series, rank: pd.Series):
    st.markdown(f"### {name} results")
    # Detailed long table
    st.dataframe(
        detail[["Method","Platform","Criterion","Weight","Score","Contribution","Weighted Sum/Score","Rank"]]
        .sort_values(["Platform","Criterion"]),
        use_container_width=True
    )
    # Summary table per platform
    summary = pd.DataFrame({
        "Method": name,
        "Platform": score.index,
        "Weighted Sum/Score": score.values,
        "Rank": rank.values
    })
    st.table(summary.sort_values("Rank"))

with st.expander("WSM — Weighted Sum Model", expanded=True):
    show_method("WSM", wsm_detail, wsm_score, wsm_rank)

with st.expander("AHP — Analytic Hierarchy Process (rating-based)", expanded=True):
    st.caption("Local priorities per criterion are derived by normalizing raw scores within each criterion.")
    show_method("AHP", ahp_detail, ahp_score, ahp_rank)

with st.expander("TOPSIS — Technique for Order Preference by Similarity to Ideal Solution", expanded=True):
    st.caption("All criteria treated as benefit; closeness to ideal solution is the method score.")
    show_method("TOPSIS", tps_detail, tps_score, tps_rank)

# ---------------------------
# Final comparison table
# ---------------------------
st.markdown("### Comparison across methods")
comparison = pd.DataFrame({
    "Platform": PLATFORMS,
    "WSM Score": wsm_score.reindex(PLATFORMS).values,
    "WSM Rank": wsm_rank.reindex(PLATFORMS).values,
    "AHP Score": ahp_score.reindex(PLATFORMS).values,
    "AHP Rank": ahp_rank.reindex(PLATFORMS).values,
    "TOPSIS Score": tps_score.reindex(PLATFORMS).values,
    "TOPSIS Rank": tps_rank.reindex(PLATFORMS).values,
})
st.table(comparison.sort_values(["WSM Rank", "AHP Rank", "TOPSIS Rank"]))
