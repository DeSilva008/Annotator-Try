import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sentence_transformers import SentenceTransformer

# 1. Load Data
filename = 'Finalized_Datset.xlsx' 
df = pd.read_excel(filename)
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 2. Behavioral Feature Engineering
def to_dt(s): return pd.to_datetime(s, errors='coerce')

df['pub_dt'] = to_dt(df['publishedDate'])
df['trav_dt'] = to_dt(df['travelDate'])
df['travel_pub_lag'] = (df['pub_dt'] - df['trav_dt']).dt.days.fillna(0)
df['is_local'] = (df['user/userLocation/name'] == df['placeInfo/address']).fillna(0).astype(int)

num_cols = ['rating', 'user/contributions/helpfulVotes', 'user/contributions/totalContributions', 'travel_pub_lag', 'is_local']
for i in range(1, 6):
    r_col = f'Review_{i}_Rating'
    df[r_col] = pd.to_numeric(df[r_col], errors='coerce').fillna(df['rating'])
    num_cols.append(r_col)

# 3. Word Embeddings
print("Generating Sentence Embeddings...")
st_model = SentenceTransformer('all-MiniLM-L6-v2')
text_data = (df['title'].fillna('') + " " + df['text'].fillna('')).tolist()
X_embeddings = st_model.encode(text_data, show_progress_bar=True)

# 4. Combine
X_combined = np.hstack([X_embeddings, df[num_cols].values])
y = df['label'].values

# 5. Split
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train Decision Tree (Hybrid)
# Using parameters that match your latest successful run
dt_model = DecisionTreeClassifier(
    class_weight='balanced', 
    max_depth=10, 
    min_samples_leaf=5,
    random_state=42
)
dt_model.fit(X_train, y_train)

# 7. Results (Textual Output)
y_pred = dt_model.predict(X_test)

print("\n" + "="*40)
print(f"Decision Tree Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print("="*40)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix (Raw) ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 8. Results (Graphical Image Output)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['Authentic (0)', 'Fake (1)'], 
            yticklabels=['Authentic (0)', 'Fake (1)'],
            cbar=True)

plt.title('Hybrid Decision Tree: Confusion Matrix', fontsize=15)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# Save image and show
plt.savefig('confusion_matrix_dt_hybrid.png', dpi=300, bbox_inches='tight')
plt.show()

