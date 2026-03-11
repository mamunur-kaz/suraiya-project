import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import helper

DATASET_PATH = 'dataset'

def load_data():
    data = []
    # Using a subset of poets if the dataset is too large to keep it fast
    # but the paper likely uses the full set. Let's try to load them all.
    poets = [p for p in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, p))]
    print(f"Loading data for {len(poets)} poets...")
    
    for poet in poets:
        poet_dir = os.path.join(DATASET_PATH, poet)
        poems = [p for p in os.listdir(poet_dir) if os.path.isdir(os.path.join(poet_dir, p))]
        
        for poem in poems:
            poem_file = os.path.join(poet_dir, poem, f"{poem}.txt")
            if os.path.exists(poem_file):
                content = helper.getStringFromFile(poem_file)
                data.append({'text': content, 'poet': poet})
    
    return pd.DataFrame(data)

def reproduce_paper_ml():
    # 1. Load Dataset
    df = load_data()
    print(f"Total poems loaded: {len(df)}")

    # 2. Filter poets with at least 10 poems for stability in classification
    counts = df['poet'].value_counts()
    top_poets = counts[counts >= 10].index
    df = df[df['poet'].isin(top_poets)]
    print(f"Poets with >= 10 poems: {len(top_poets)}")
    print(f"Remaining poems: {len(df)}")

    # 3. Vectorization (TF-IDF is standard for stylometry)
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['text'])
    y = df['poet']

    # 4. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Model Training (Naive Bayes is a common baseline in stylometric papers)
    print("Training model...")
    clf = MultinomialNB()
    clf.fit(X_train, y_train)

    # 6. Evaluation
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n--- Stylometric Analysis Results ---")
    print(f"Accuracy: {acc:.4f}")
    
    # Use only labels present in y_test to avoid length mismatch
    labels_in_test = sorted(list(set(y_test)))
    print(f"\nClassification Report (Top 5 Poets with {len(labels_in_test)} classes in test set):")
    report = classification_report(y_test, y_pred, labels=labels_in_test, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report).transpose().sort_values(by='support', ascending=False)
    # Remove macro/weighted average for showing specific poets
    poet_report = report_df[~report_df.index.isin(['accuracy', 'macro avg', 'weighted avg'])]
    print(poet_report.head(5))

    return acc

if __name__ == "__main__":
    reproduce_paper_ml()
