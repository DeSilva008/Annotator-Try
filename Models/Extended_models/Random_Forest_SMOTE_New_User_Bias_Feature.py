import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
from imblearn.over_sampling import SMOTE

# 1. Robust Loading
filename = 'Finalized_Datset.xlsx'
df = pd.read_excel(filename)
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 2. FEATURE ENGINEERING (Adding Suggestion #4)
def to_dt(s): return pd.to_datetime(s, errors='coerce')

# Temporal & Spatial
df['pub_dt'] = to_dt(df['publishedDate'])
df['trav_dt'] = to_dt(df['travelDate'])
df['lag_days'] = (df['pub_dt'] - df['trav_dt']).dt.days.fillna(0)
df['is_local'] = (df['user/userLocation/name'] == df['placeInfo/address']).astype(int)

# --- NEW FEATURE: Suggestion #4 (New User Bias) ---
# Check if the user has 0 contributions and no previous reviews in your data
df['is_empty_history'] = ((df['user/contributions/totalContributions'].fillna(0) == 0) & 
                          (df['Review_1_Text'].isna())).astype(int)

# Numerical & Historical
num_cols = ['rating', 'user/contributions/helpfulVotes', 'user/contributions/totalContributions', 
            'lag_days', 'is_local', 'is_empty_history']
for i in range(1, 6):
    r_col = f'Review_{i}_Rating'
    df[r_col] = pd.to_numeric(df[r_col], errors='coerce').fillna(df['rating'])
    num_cols.append(r_col)

# 3. Word Embeddings
print("Generating Sentence Embeddings...")
st_model = SentenceTransformer('all-MiniLM-L6-v2')
text_data = (df['title'].fillna('') + " " + df['text'].fillna('')).tolist()
X_embeddings = st_model.encode(text_data, show_progress_bar=True)

# 4. Combine and Scale
scaler = StandardScaler()
X_meta = scaler.fit_transform(df[num_cols].fillna(0))
X_combined = np.hstack([X_embeddings, X_meta])
y = df['label'].values

# 5. Split and SMOTE
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42, stratify=y)

print("Applying SMOTE to balance classes...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# 6. TRAIN RANDOM FOREST (Suggestion #1)
# Random Forest reduces the "noise" of the single Decision Tree
print("Training Random Forest... this is faster than SVM.")
rf_model = RandomForestClassifier(
    n_estimators=100, 
    class_weight='balanced', 
    max_depth=12, 
    random_state=42
)
rf_model.fit(X_train_res, y_train_res)

# 7. Results
y_pred = rf_model.predict(X_test)

print("\n" + "="*40)
print(f"Random Forest + NewUser Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print("="*40)
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))