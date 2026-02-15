import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from scipy.sparse import hstack

# --- PATH HELPER: Locates your Excel file automatically ---
filename = 'Finalized_Datset.xlsx'  # Change this if your file name is slightly different
if os.path.exists(filename):
    file_path = filename
elif os.path.exists(os.path.join('..', filename)):
    file_path = os.path.join('..', filename)
else:
    # If it still can't find it, we'll try to find any .xlsx file in the folder
    xlsx_files = [f for f in os.listdir('.') if f.endswith('.xlsx')]
    if xlsx_files:
        file_path = xlsx_files[0]
    else:
        raise FileNotFoundError(f"Could not find {filename}. Please ensure it is in the same folder as this script.")

print(f"Loading data from: {file_path}")

# 1. Load the dataset (Use sheet_name if your data isn't on the first sheet)
df = pd.read_excel(file_path)

# 2. Data Cleaning
# Ensure we only work with rows that have a label and text
df = df.dropna(subset=['text', 'Final_Verdict'])
df['label'] = df['Final_Verdict'].map({'Authentic': 0, 'Fake': 1})

# 3. Text Feature Engineering (Merging History)
hist_cols = ['Review_1_Text', 'Review_2_Text', 'Review_3_Text', 'Review_4_Text', 'Review_5_Text']
df['combined_text'] = df['text'].fillna('')
for col in hist_cols:
    df['combined_text'] += " " + df[col].fillna('')

# 4. Numerical Feature Engineering (Behavioral Signals)
# These features help identify bots/spammers regardless of the text they write
df['user_contribs'] = df['user/contributions/totalContributions'].fillna(0)
df['review_rating'] = df['rating'].fillna(df['rating'].mean())

# 5. Train/Test Split
X_train_text, X_test_text, X_train_num, X_test_num, y_train, y_test = train_test_split(
    df['combined_text'], 
    df[['user_contribs', 'review_rating']], 
    df['label'], 
    test_size=0.2, 
    random_state=42, 
    stratify=df['label']
)

# 6. Vectorization (TF-IDF Bag of Words)
tfidf = TfidfVectorizer(stop_words='english', max_features=3000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

# 7. Merge Text and Numerical Features
X_train_combined = hstack([X_train_tfidf, X_train_num.values])
X_test_combined = hstack([X_test_tfidf, X_test_num.values])

# 8. Model Training
model = LogisticRegression(class_weight='balanced', solver='liblinear', max_iter=1000, random_state=42)
model.fit(X_train_combined, y_train)

# 9. Evaluation
y_pred = model.predict(X_test_combined)

print("\n" + "="*30)
print(f"Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print("="*30)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))