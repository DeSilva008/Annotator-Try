import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
from imblearn.over_sampling import SMOTE

# 1. Load Data
# Using the CSV name that worked in your previous step
# Change these lines in Snippet 2:
filename = 'Finalized_Datset.xlsx'  # Your Excel file
df = pd.read_excel(filename)        # Use read_excel, not read_csv
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 2. Advanced Feature Engineering (The signals that made the DT succeed)
def to_dt(s): return pd.to_datetime(s, errors='coerce')

df['pub_dt'] = to_dt(df['publishedDate'])
df['trav_dt'] = to_dt(df['travelDate'])
df['lag_days'] = (df['pub_dt'] - df['trav_dt']).dt.days.fillna(0)
df['is_local'] = (df['user/userLocation/name'] == df['placeInfo/address']).astype(int)

# Numerical & Historical Ratings
num_cols = ['rating', 'user/contributions/helpfulVotes', 'user/contributions/totalContributions', 'lag_days', 'is_local']
for i in range(1, 6):
    r_col = f'Review_{i}_Rating'
    if r_col in df.columns:
        df[r_col] = pd.to_numeric(df[r_col], errors='coerce').fillna(df['rating'])
        num_cols.append(r_col)

# 3. Word Embeddings (Semantic Signals)
print("Encoding text into high-dimensional embeddings...")
st_model = SentenceTransformer('all-MiniLM-L6-v2')
text_data = (df['title'].fillna('') + " " + df['text'].fillna('')).tolist()
X_embeddings = st_model.encode(text_data, show_progress_bar=True)

# 4. Combine and Scale
# SVM is extremely sensitive to scale, so we MUST scale the metadata
scaler = StandardScaler()
X_meta = scaler.fit_transform(df[num_cols].fillna(0))
X_combined = np.hstack([X_embeddings, X_meta])
y = df['label'].values

# 5. Split
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Apply SMOTE (The Secret Weapon)
# This creates synthetic fake reviews to balance the training set perfectly
print(f"Applying SMOTE... (Original fake count in training: {sum(y_train==1)})")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print(f"SMOTE Complete. Training on {len(X_train_res)} samples.")

# 7. Train Linear SVM
# We use a linear kernel as it's less prone to overfitting on small fake samples
svm_model = SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42)
svm_model.fit(X_train_res, y_train_res)

# 8. Evaluation
y_pred = svm_model.predict(X_test)

print("\n" + "="*40)
print(f"SVM + SMOTE Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print("="*40)
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))