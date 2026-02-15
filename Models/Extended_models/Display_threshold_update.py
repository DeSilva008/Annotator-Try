import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema

# 1. Load your results
df = pd.read_excel("Finalized_Unsupervised_Spam_Scores.xlsx")
scores = df['Final_Spam_Score'].values

# 2. Generate smooth density curve (KDE)
kde = gaussian_kde(scores)
x_range = np.linspace(0, 1, 1000)
y_values = kde(x_range)

# 3. Find ALL local minima (valleys)
# argrelextrema finds points where the value is lower than its neighbors
minima_indices = argrelextrema(y_values, np.less)[0]
valleys = x_range[minima_indices]

# 4. Strategy: Pick the "Deepest" Valley in the middle of the distribution
# We ignore valleys too close to 0 or 1 (boundary noise)
filtered_valleys = [v for v in valleys if 0.3 < v < 0.9]

if filtered_valleys:
    # Pick the valley with the lowest density (the "truest" gap)
    t_gap = filtered_valleys[np.argmin(kde(filtered_valleys))]
    print(f"✅ Deepest Natural Valley detected at: {t_gap:.4f}")
else:
    t_gap = 0.5  # Fallback to absolute midpoint if no clear valley exists
    print("⚠️ No clear natural valley detected. Using default 0.5.")

# 5. Visual Confirmation
plt.figure(figsize=(10, 6))
plt.plot(x_range, y_values, label='Data Density', color='blue')
plt.fill_between(x_range, y_values, alpha=0.2, color='blue')
plt.axvline(t_gap, color='red', linestyle='--', label=f'Detected Valley: {t_gap:.3f}')
plt.title("Automated Natural Valley Detection")
plt.xlabel("Spam Score")
plt.ylabel("Density")
plt.legend()
plt.show()