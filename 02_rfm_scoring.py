import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

df = pd.read_csv("data/claims_raw.csv", parse_dates=["claim_date"])

df_approved = df[df["status"] == "Approved"].copy()

snapshot_date = df_approved["claim_date"].max() + pd.Timedelta(days=1)

rfm = df_approved.groupby("member_id").agg(
    recency=("claim_date", lambda x: (snapshot_date - x.max()).days),
    frequency=("claim_id", "count"),
    monetary=("approved_amount", "sum"),
).reset_index()

def score_column(series, ascending=True, n=5):
    labels = list(range(1, n + 1))
    if not ascending:
        labels = labels[::-1]
    return pd.qcut(series, q=n, labels=labels, duplicates="drop").astype(int)

rfm["R_score"] = score_column(rfm["recency"], ascending=False)
rfm["F_score"] = score_column(rfm["frequency"], ascending=True)
rfm["M_score"] = score_column(rfm["monetary"], ascending=True)

rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

def segment(row):
    if row["RFM_score"] >= 12:
        return "High Risk"
    elif row["RFM_score"] >= 9:
        return "Watch"
    elif row["RFM_score"] >= 6:
        return "Moderate"
    else:
        return "Low Risk"

rfm["segment"] = rfm.apply(segment, axis=1)

os.makedirs("output", exist_ok=True)
rfm.to_csv("output/rfm_scores.csv", index=False)

print("=== RFM Scoring Complete ===")
print(f"Total members scored: {len(rfm)}")
print(f"\nSegment distribution:\n{rfm['segment'].value_counts().to_string()}")
print(f"\nTop 10 High Risk members:")
print(rfm[rfm["segment"] == "High Risk"]
      .sort_values("RFM_score", ascending=False)
      .head(10)[["member_id", "recency", "frequency", "monetary", "RFM_score", "segment"]]
      .to_string(index=False))

fig = plt.figure(figsize=(14, 10))
fig.suptitle("Member RFM Analysis — Health Insurance Claims", fontsize=14, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

segment_colors = {
    "High Risk": "#D85A30",
    "Watch": "#BA7517",
    "Moderate": "#378ADD",
    "Low Risk": "#1D9E75",
}
seg_counts = rfm["segment"].value_counts()

ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(seg_counts.index, seg_counts.values,
               color=[segment_colors[s] for s in seg_counts.index], width=0.6)
ax1.set_title("Member segments", fontsize=11)
ax1.set_ylabel("Count")
ax1.tick_params(axis="x", rotation=15)
for bar, val in zip(bars, seg_counts.values):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, str(val),
             ha="center", va="bottom", fontsize=9)

ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(rfm["recency"], bins=30, color="#378ADD", alpha=0.8, edgecolor="white")
ax2.set_title("Recency distribution (days)", fontsize=11)
ax2.set_xlabel("Days since last claim")
ax2.set_ylabel("Count")

ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(rfm["frequency"], bins=20, color="#1D9E75", alpha=0.8, edgecolor="white")
ax3.set_title("Frequency distribution", fontsize=11)
ax3.set_xlabel("Number of claims")
ax3.set_ylabel("Count")

ax4 = fig.add_subplot(gs[1, 0:2])
scatter_colors = [segment_colors[s] for s in rfm["segment"]]
sc = ax4.scatter(rfm["frequency"], rfm["monetary"], c=scatter_colors, alpha=0.6, s=40)
ax4.set_title("Frequency vs monetary (by segment)", fontsize=11)
ax4.set_xlabel("Claim frequency")
ax4.set_ylabel("Total approved amount (IDR equiv.)")
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=v, label=k) for k, v in segment_colors.items()]
ax4.legend(handles=legend_elements, fontsize=8)

ax5 = fig.add_subplot(gs[1, 2])
monetary_by_seg = rfm.groupby("segment")["monetary"].mean().reindex(segment_colors.keys())
ax5.barh(monetary_by_seg.index, monetary_by_seg.values,
         color=[segment_colors[s] for s in monetary_by_seg.index])
ax5.set_title("Avg monetary by segment", fontsize=11)
ax5.set_xlabel("Avg approved amount")

plt.savefig("output/rfm_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved to output/rfm_analysis.png")