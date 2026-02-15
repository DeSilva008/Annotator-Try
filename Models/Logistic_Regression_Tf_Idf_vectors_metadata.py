import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

# 1. Load the dataset
filename = 'Finalized_Datset.xlsx' 
df = pd.read_excel(filename) 
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 2. Behavioral Feature Engineering
meta_cols = [
    'rating', 
    'user/contributions/helpfulVotes', 
    'user/contributions/totalContributions',
    'Times Visited', 
    'Review_1_Rating', 'Review_2_Rating', 'Review_3_Rating', 'Review_4_Rating', 'Review_5_Rating'
]

for col in meta_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

hist_ratings = df[['Review_1_Rating', 'Review_2_Rating', 'Review_3_Rating', 'Review_4_Rating', 'Review_5_Rating']]
df['avg_hist_rating'] = hist_ratings.mean(axis=1)
df['rating_deviation'] = np.abs(df['rating'] - df['avg_hist_rating'])

final_meta_cols = meta_cols + ['rating_deviation']

# 3. Text Merging
hist_text_cols = ['Review_1_Text', 'Review_2_Text', 'Review_3_Text', 'Review_4_Text', 'Review_5_Text']
df['combined_text'] = df['text'].fillna('')
for col in hist_text_cols:
    df['combined_text'] += " " + df[col].fillna('')

# 4. Train/Test Split
X_train_text, X_test_text, X_train_meta, X_test_meta, y_train, y_test = train_test_split(
    df['combined_text'],
    df[final_meta_cols],
    df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# 5. Feature Scaling
scaler = StandardScaler()
X_train_meta_scaled = scaler.fit_transform(X_train_meta)
X_test_meta_scaled = scaler.transform(X_test_meta)

# 6. Text Vectorization (TF-IDF)
tfidf = TfidfVectorizer(stop_words='english', max_features=2000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

# 7. Combine Features
X_train_combined = hstack([X_train_tfidf, X_train_meta_scaled])
X_test_combined = hstack([X_test_tfidf, X_test_meta_scaled])

# 8. Train Model
model = LogisticRegression(class_weight='balanced', solver='liblinear', random_state=42)
model.fit(X_train_combined, y_train)

# 9. Results (Textual Output)
y_pred = model.predict(X_test_combined)

print("\n" + "="*40)
print(f"Metadata-Enhanced Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print("="*40)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix (Raw) ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 10. Results (Graphical Image Output)
# This creates the visual heatmap for your report
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Authentic (0)', 'Fake (1)'], 
            yticklabels=['Authentic (0)', 'Fake (1)'],
            cbar=True)

plt.title('Confusion Matrix Visualization', fontsize=15)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# Save the image automatically to your folder
plt.savefig('confusion_matrix_lr.png', dpi=300, bbox_inches='tight')
plt.show()

