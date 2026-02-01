import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load your results
df = pd.read_excel("Finalized_Unsupervised_Spam_Scores.xlsx")
scores = df['Final_Spam_Score']

# 1. Sigma Rule (Mean + 2*STD)
sigma_threshold = scores.mean() + (2 * scores.std())

# 2. Percentile Method (95th Percentile)
percentile_threshold = scores.quantile(0.95)

# 3. Natural Gap (Kernel Density Estimation - KDE)
# We look for the local minimum in the density plot after the main peak
from scipy.stats import gaussian_kde
density = gaussian_kde(scores)
xs = np.linspace(0, 1, 200)
ys = density(xs)
# Simple heuristic for the gap: finding the low point between 0.5 and 0.8
gap_region = (xs > 0.5) & (xs < 0.8)
gap_threshold = xs[gap_region][np.argmin(ys[gap_region])]

# 4. Absolute Heuristic
absolute_threshold = 0.50

# --- CALCULATE CONSENSUS ---
all_thresholds = [sigma_threshold, percentile_threshold, gap_threshold, absolute_threshold]
consensus_threshold = np.mean(all_thresholds)

print(f"1. Sigma Rule Threshold:     {sigma_threshold:.3f}")
print(f"2. Percentile (95th):         {percentile_threshold:.3f}")
print(f"3. Natural Gap:               {gap_threshold:.3f}")
print(f"4. Absolute Baseline:         {absolute_threshold:.3f}")
print(f"\n✅ FINAL CONSENSUS THRESHOLD: {consensus_threshold:.3f}")