import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Data
df_system = pd.read_excel("system_annotated.xlsx")
df_manual = pd.read_excel("manual_annotated.xlsx")

# 2. Merge on ID
merged_df = pd.merge(df_system, df_manual, on='id', suffixes=('_sys', '_man'))

# 3. CLEANING: Remove rows with NaN (Missing labels)
# This is the critical fix for your error!
merged_df = merged_df.dropna(subset=['Final_Verdict_sys', 'Final_Verdict_man'])

# 4. Map to Binary
y_pred = merged_df['Final_Verdict_sys'].map({'Fake': 1, 'Authentic': 0})
y_true = merged_df['Final_Verdict_man'].map({'Fake': 1, 'Authentic': 0})

# Double-check if mapping caused NaNs (e.g. if you used 'Real' instead of 'Authentic')
if y_true.isnull().any() or y_pred.isnull().any():
    print("⚠️ Warning: Some labels didn't match 'Fake' or 'Authentic'. Check your spelling!")
    merged_df = merged_df.dropna() # Final fallback cleaning

# 5. Calculate Metrics
print(f"--- 📊 Validated Samples: {len(y_true)} ---")
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_true, y_pred):.4f}")

# 6. Visualization

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Auth', 'Fake'], yticklabels=['Auth', 'Fake'])
plt.ylabel('Manual Label')
plt.xlabel('System Label')
plt.show()