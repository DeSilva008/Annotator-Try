import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# 1. Load your results
df = pd.read_excel("Finalized_Unsupervised_Spam_Scores.xlsx")
scores = df['Final_Spam_Score'].values

# --- CALCULATE THE 4 THRESHOLDS ---

# Method 1: Sigma Rule (Statistical Outlier)
t_sigma = np.mean(scores) + (2 * np.std(scores))

# Method 2: Percentile (Top 5% expected fraud)
t_p95 = np.percentile(scores, 95)

# Method 3: Absolute Baseline (Theoretical Midpoint)
t_abs = 0.50

# Method 4: Natural Gap (Density Minimum)
# Using Kernel Density Estimation to find the valley between 0.4 and 0.8
kde = gaussian_kde(scores)
x_range = np.linspace(0.4, 0.8, 100)
t_gap = x_range[np.argmin(kde(x_range))]

# --- CALCULATE FINAL CONSENSUS ---
t_final = (t_sigma + t_p95 + t_abs + t_gap) / 4

# --- GENERATE SUMMARY DATA ---
methods = {
    "Sigma Rule (Mean + 2SD)": t_sigma,
    "95th Percentile": t_p95,
    "Absolute Baseline": t_abs,
    "Natural Gap": t_gap,
    "FINAL CONSENSUS": t_final
}

summary_data = []
for name, val in methods.items():
    count = np.sum(scores >= val)
    percentage = (count / len(scores)) * 100
    summary_data.append([name, round(val, 4), count, f"{percentage:.2f}%"])

summary_df = pd.DataFrame(summary_data, columns=["Method", "Threshold Value", "Reviews Flagged", "% of Dataset"])

# --- VISUALIZATION ---
plt.figure(figsize=(12, 7))
plt.hist(scores, bins=100, color='lightgray', alpha=0.7, label="Score Distribution")
colors = ['blue', 'green', 'orange', 'purple']
for i, (name, val) in enumerate(list(methods.items())[:-1]):
    plt.axvline(val, color=colors[i], linestyle='--', label=f"{name}: {val:.3f}")

plt.axvline(t_final, color='red', linewidth=3, label=f"CONSENSUS: {t_final:.3f}")
plt.title("Multi-Method Threshold Analysis (18,000 Reviews)")
plt.xlabel("Spam Score")
plt.ylabel("Number of Reviews")
plt.legend()
plt.show()

print(summary_df)

# Save Final Classification
#df['Final_Verdict'] = df['Final_Spam_Score'].apply(lambda x: 'Fake' if x >= t_final else 'Authentic')
#df.to_excel("Final_Classified_TripAdvisor_Dataset.xlsx", index=False)