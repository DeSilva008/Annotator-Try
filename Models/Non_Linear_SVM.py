import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
from imblearn.over_sampling import SMOTE

# 1. Robust Excel Loading
filename = 'Finalized_Datset.xlsx'
if os.path.exists(filename):
    path = filename
elif os.path.exists(os.path.join('..', filename)):
    path = os.path.join('..', filename)
else:
    raise FileNotFoundError(f"Could not find {filename}")

df = pd.read_excel(path)
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 2. Behavioral Feature Engineering
def to_dt(s): return pd.to_datetime(s, errors='coerce')
df['pub_dt'] = to_dt(df['publishedDate'])
df['trav_dt'] = to_dt(df['travelDate'])
df['lag_days'] = (df['pub_dt'] - df['trav_dt']).dt.days.fillna(0)
df['is_local'] = (df['user/userLocation/name'] == df['placeInfo/address']).astype(int)

num_cols = ['rating', 'user/contributions/helpfulVotes', 'user/contributions/totalContributions', 'lag_days', 'is_local']
for i in range(1, 6):
    r_col = f'Review_{i}_Rating'
    if r_col in df.columns:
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
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Applying SMOTE to training data...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# 6. Train NON-LINEAR SVM (RBF Kernel)
print("Training RBF SVM... (This may take a few minutes)")
svm_rbf = SVC(kernel='rbf', C=1.0, class_weight='balanced', random_state=42)
svm_rbf.fit(X_train_res, y_train_res)

# 7. Results (Textual Output)
y_pred = svm_rbf.predict(X_test)

print("\n" + "="*40)
print(f"RBF SVM Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print("="*40)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix (Raw) ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 8. Results (Graphical Image Output)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
            xticklabels=['Authentic (0)', 'Fake (1)'], 
            yticklabels=['Authentic (0)', 'Fake (1)'],
            cbar=True)

plt.title('Non-Linear SVM (RBF): Confusion Matrix', fontsize=15)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# Save image and show
plt.savefig('confusion_matrix_svm.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nProcess Complete: Image saved as 'confusion_matrix_svm.png'")