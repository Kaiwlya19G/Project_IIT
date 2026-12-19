import pandas as pd
import numpy as np
import os
import warnings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics import accuracy_score, classification_report

# Ignore Warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
RERANKER_NAME = 'cross-encoder/nli-distilroberta-base'
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

print("🚀 Initializing Validator (High-Precision Logic)...")
embedder_model = SentenceTransformer(MODEL_NAME)
reranker = CrossEncoder(RERANKER_NAME)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ".", " ", ""]
)


def run_evaluation():
    # 1. Load Data
    if not os.path.exists("train.csv"):
        print("❌ 'train.csv' not found.")
        return
    df = pd.read_csv("train.csv")
    print(f"📊 Loaded {len(df)} rows.")

    # 2. Ingest Novels
    unique_books = df['book_name'].unique()
    novel_data = {}
    print("📚 Indexing Novels...")
    for book in unique_books:
        possible_names = [f"{book}.txt", f"{book}.TXT", f"{book.lower()}.txt", f"{book.title()}.txt"]
        file_path = None
        for name in possible_names:
            if os.path.exists(name):
                file_path = name
                break
        if file_path:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            chunks = text_splitter.split_text(content)
            embeddings = embedder_model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
            novel_data[book] = (chunks, embeddings)
        else:
            print(f"⚠️ Novel not found: {book}")

    # 3. Run Predictions
    y_true = []
    y_pred = []
    correct_count = 0

    print("\n🔍 Testing Accuracy...")
    for i, row in df.iterrows():
        n_title = row['book_name']
        backstory = row['content']
        char_name = row['char']

        label_text = str(row['label']).lower().strip()
        actual_label = 1 if 'consistent' in label_text else 0
        y_true.append(actual_label)

        prediction = 1  # Default Consistent

        if n_title in novel_data:
            chunks, chunk_embeddings = novel_data[n_title]

            # Retrieval
            query_text = f"{char_name}: {backstory}"
            query_vec = np.array(embedder_model.encode(query_text))
            scores = np.dot(chunk_embeddings, query_vec.T).flatten()
            top_k_indices = np.argsort(scores)[-3:][::-1]

            # --- FINAL LOGIC WITH PROBABILITY ---
            candidate_pairs = [[chunks[idx], backstory] for idx in top_k_indices]
            nli_logits = reranker.predict(candidate_pairs)

            # Softmax Calculation
            exp_scores = np.exp(nli_logits)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            is_contradiction = False

            for p in probs:
                contradiction_score = p[0]  # Label 0
                entailment_score = p[1]  # Label 1

                # AGGRESSIVE CONSISTENCY CHECK
                # Sirf tabhi contradict karo jab 90% sure ho
                if contradiction_score > 0.90:
                    is_contradiction = True
                    break

                # Agar thoda bhi Entailment hai, toh Consistent hai
                if entailment_score > 0.5:
                    is_contradiction = False
                    break

            if is_contradiction:
                prediction = 0
            else:
                prediction = 1

        y_pred.append(prediction)

        if prediction == actual_label:
            correct_count += 1

        if (i + 1) % 10 == 0:
            print(f"   Processed {i + 1}/{len(df)} | Acc: {correct_count / (i + 1):.2%}")

    # 4. Results
    acc = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 40)
    print(f"🎯 FINAL ACCURACY: {acc:.2%}")
    print("=" * 40)
    print(classification_report(y_true, y_pred, target_names=['Contradict', 'Consistent']))


if __name__ == "__main__":
    run_evaluation()