import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
from imblearn.over_sampling import SMOTE

# 1. Load Data
filename = 'Finalized_Datset.xlsx'
df = pd.read_excel(filename)
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 2. Features (Keeping the "is_empty_history" fix)
def to_dt(s): return pd.to_datetime(s, errors='coerce')
df['pub_dt'] = to_dt(df['publishedDate'])
df['trav_dt'] = to_dt(df['travelDate'])
df['lag_days'] = (df['pub_dt'] - df['trav_dt']).dt.days.fillna(0)
df['is_local'] = (df['user/userLocation/name'] == df['placeInfo/address']).astype(int)

# Suggestion #4: New User Bias flag
df['is_empty_history'] = ((df['user/contributions/totalContributions'].fillna(0) == 0) & 
                          (df['Review_1_Text'].isna())).astype(int)

num_cols = ['rating', 'user/contributions/helpfulVotes', 'user/contributions/totalContributions', 
            'lag_days', 'is_local', 'is_empty_history']
for i in range(1, 6):
    r_col = f'Review_{i}_Rating'
    df[r_col] = pd.to_numeric(df[r_col], errors='coerce').fillna(df['rating'])
    num_cols.append(r_col)

# 3. Embeddings
print("Generating Semantic Embeddings...")
st_model = SentenceTransformer('all-MiniLM-L6-v2')
text_data = (df['title'].fillna('') + " " + df['text'].fillna('')).tolist()
X_embeddings = st_model.encode(text_data, show_progress_bar=True)

# 4. Final Preparation
scaler = StandardScaler()
X_meta = scaler.fit_transform(df[num_cols].fillna(0))
X_combined = np.hstack([X_embeddings, X_meta])
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42, stratify=y)

print("Applying SMOTE...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# 5. Training
rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', max_depth=12, random_state=42)
rf_model.fit(X_train_res, y_train_res)

# 6. ADJUSTING THE THRESHOLD
probs = rf_model.predict_proba(X_test)[:, 1]
threshold = 0.20
y_pred_adjusted = (probs >= threshold).astype(int)

# 7. Textual Results
print(f"\n" + "="*40)
print(f"Adjusted Random Forest (Threshold: {threshold})")
print(f"Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred_adjusted):.4f}")
print("="*40)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred_adjusted))

print("\n--- Confusion Matrix (Raw) ---")
cm = confusion_matrix(y_test, y_pred_adjusted)
print(cm)

# 8. Graphical Confusion Matrix (Image Output)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=['Authentic (0)', 'Fake (1)'], 
            yticklabels=['Authentic (0)', 'Fake (1)'],
            cbar=True)

plt.title(f'Random Forest (Threshold {threshold}): Confusion Matrix', fontsize=15)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# Save image and show
plt.savefig('confusion_matrix_rf.png', dpi=300, bbox_inches='tight')
plt.show()
