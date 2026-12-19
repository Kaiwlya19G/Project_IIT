import pathway as pw
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np
import pandas as pd
import os
import warnings

# Ignore Warnings
warnings.filterwarnings('ignore')

# CONFIGURATION
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
RERANKER_NAME = 'cross-encoder/nli-distilroberta-base'
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100



# PATHWAY PIPELINE COMPONENTS

class Embedder:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def __call__(self, text):
        return self.model.encode(text).tolist()


embedder = Embedder()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""]
)


# MAIN EXECUTION

def run_kdsh_pipeline():
    print(" Initializing Pathway RAG Pipeline (NLI Logic Enabled)...")

    # Load NLI Reranker
    reranker = CrossEncoder(RERANKER_NAME)

    # --- PATHWAY INTEGRATION (FIXED) ---
    class InputSchema(pw.Schema):
        id: int
        book_name: str
        content: str
        char: str

    print(" Attempting to ingest via Pathway...")
    try:
        t_data = pw.io.csv.read("test.csv", schema=InputSchema, mode="static")
        test_df = pw.debug.table_to_pandas(t_data)
        print(" Data Ingested successfully via Pathway Framework.")
    except Exception as e:
        print(f" Pathway Error: {e}")
        test_df = pd.read_csv("test.csv")


    final_results = []
    unique_books = test_df['book_name'].unique()
    novel_data = {}

    # Ingest Novels (Smart Loader)
    for book in unique_books:
        print(f" Indexing Narrative: {book}")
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
            embeddings = embedder.model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
            novel_data[book] = (chunks, embeddings)
        else:
            print(f" Warning: Novel not found for '{book}'")

    # Process Backstories
    total_rows = len(test_df)

    for i, (_, row) in enumerate(test_df.iterrows()):
        s_id = row['id']
        n_title = row['book_name']
        backstory = row['content']
        char_name = row['char']

        print(f"[{i + 1}/{total_rows}]  Analyzing ID {s_id} ({char_name})...")

        if n_title in novel_data:
            chunks, chunk_embeddings = novel_data[n_title]

            # Retrieval
            query_text = f"{char_name}: {backstory}"
            query_vec = np.array(embedder(query_text))
            scores = np.dot(chunk_embeddings, query_vec.T).flatten()
            top_k_indices = np.argsort(scores)[-3:][::-1]  # Check Top 3 chunks

            # --- FINAL LOGIC (Softmax Probability) ---
            candidate_pairs = [[chunks[idx], backstory] for idx in top_k_indices]
            nli_logits = reranker.predict(candidate_pairs)


            exp_scores = np.exp(nli_logits)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            is_contradiction = False
            best_chunk_idx = top_k_indices[0]
            confidence_score = 0.0

            for idx, p in enumerate(probs):
                contradiction_score = p[0]  # Label 0 = Contradiction
                entailment_score = p[1]  # Label 1 = Entailment

                # Rule 1
                if contradiction_score > 0.50:
                    is_contradiction = True
                    confidence_score = contradiction_score
                    best_chunk_idx = top_k_indices[idx]
                    break

                # Rule 2: (Stop Checking)
                if entailment_score > 0.50:
                    is_contradiction = False
                    confidence_score = entailment_score
                    best_chunk_idx = top_k_indices[idx]
                    break

            evidence_text = chunks[best_chunk_idx][:200].replace('\n', ' ')

            if is_contradiction:
                prediction = 0
                rationale = f"Direct Contradiction: Logic model detected explicit mismatch (Conf: {confidence_score:.2f}). Evidence: \"{evidence_text}...\""
            else:
                prediction = 1
                rationale = f"Consistent: No explicit contradiction found (Silence/Entailment). Evidence context: \"{evidence_text}...\""

        else:
            prediction = 0
            rationale = "Error: Novel text file not found."

        final_results.append({
            "Story ID": s_id,
            "Prediction": prediction,
            "Rationale": rationale
        })

    pd.DataFrame(final_results).to_csv("results.csv", index=False)
    print("\n Final Submission Generated Successfully!")


if __name__ == "__main__":
    run_kdsh_pipeline()