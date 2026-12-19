# AI-Based Story Consistency & Contradiction Detection

An NLP-based system that analyzes character backstories against original novel content to identify inconsistencies, contradictions, and unsupported claims using semantic retrieval and Natural Language Inference (NLI).

## Overview

This project implements an AI-driven pipeline for detecting story-level inconsistencies. Given a character's backstory or a textual claim, the system retrieves relevant passages from the source novel and evaluates whether the claim is consistent with the original narrative.

The goal is to identify potential story hallucinations and contradictions by grounding predictions in the actual text rather than relying solely on language-model intuition.

## Key Features

- **Semantic Search:** Generates sentence embeddings to identify relevant passages from source novels.
- **Text Chunking:** Splits long narrative texts into manageable chunks with overlapping context.
- **Context Retrieval:** Retrieves the top relevant passages for a given character and backstory.
- **NLI-Based Analysis:** Uses a Cross-Encoder model to assess relationships between retrieved narrative evidence and the input claim.
- **Contradiction Detection:** Identifies potential conflicts between the backstory and source text.
- **Evidence-Based Predictions:** Generates a prediction along with a supporting textual rationale.
- **Automated Evaluation:** Evaluates predictions against labeled data and generates classification metrics.

## Architecture

```mermaid
flowchart TD
    A[Input CSV Dataset] --> B[Pathway Data Ingestion]
    B --> C[Character Backstory]
    D[Original Novel Text] --> E[Text Chunking]
    E --> F[Sentence Embeddings]
    C --> G[Query Embedding]
    G --> H[Semantic Retrieval]
    F --> H
    H --> I[Top Relevant Passages]
    I --> J[Cross-Encoder NLI]
    C --> J
    J --> K[Consistency / Contradiction Analysis]
    K --> L[Prediction and Evidence Rationale]
    L --> M[Results CSV]
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Pathway | Data ingestion pipeline |
| Pandas | Dataset processing and results |
| NumPy | Embedding similarity and numerical operations |
| Sentence Transformers | Semantic text embeddings |
| Cross-Encoder | NLI-based consistency analysis |
| PyTorch | Deep learning model backend |
| LangChain Text Splitters | Narrative chunking |

## Models Used

**Embedding Model**

`sentence-transformers/all-MiniLM-L6-v2`

Used to encode narrative chunks and character backstories into vector representations for semantic retrieval.

**NLI Model**

`cross-encoder/nli-distilroberta-base`

Used to analyze relationships between retrieved narrative passages and input backstories.

## Project Structure

```text
Project_IIT/
│
├── main.py                     # Main prediction pipeline
├── evaluate.py                 # Model evaluation
├── requirements.txt            # Python dependencies
│
├── train.csv                   # Training dataset
├── test.csv                    # Test dataset
├── results.csv                 # Generated predictions
│
├── In search of the castaways.txt
├── The Count of Monte Cristo.txt
│                               # Source novel texts
│
├── kaiwlya_gunjal_report.pdf   # Project report
└── README.md
```

## How It Works

1. **Data Ingestion:** The input dataset is loaded using Pathway's CSV integration, with a Pandas fallback.
2. **Narrative Processing:** Original novel texts are divided into overlapping chunks to preserve useful context.
3. **Embedding Generation:** The Sentence Transformer converts narrative chunks into semantic vector representations.
4. **Context Retrieval:** The input character and backstory are encoded into a query vector. The system retrieves the three most relevant narrative chunks using similarity scores.
5. **NLI Analysis:** Retrieved passages are evaluated against the backstory using the Cross-Encoder.
6. **Prediction:** The system applies confidence-based decision logic to classify the backstory as consistent or contradictory.
7. **Evidence Generation:** A relevant source passage is included in the generated rationale.
8. **Output:** Predictions and rationales are exported to `results.csv`.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Kaiwlya19G/Project_IIT.git
cd Project_IIT
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The embedding and NLI models are downloaded automatically from Hugging Face when initialized for the first time.

## Usage

### Generate Predictions

Run the main pipeline:

```bash
python main.py
```

The script processes the test dataset, retrieves relevant passages, performs consistency analysis, and generates:

```text
results.csv
```

### Evaluate the Pipeline

Run the evaluation script:

```bash
python evaluate.py
```

The evaluation pipeline uses the labeled training dataset to calculate:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report

## Dataset Format

The input CSV files are expected to contain the following fields:

| Column | Description |
|---|---|
| `id` | Unique story or sample identifier |
| `book_name` | Name of the source novel |
| `content` | Character backstory or statement |
| `char` | Character associated with the statement |
| `label` | Ground-truth consistency label (evaluation dataset) |

The test dataset is used for prediction, while the training dataset is used for evaluation.

## Output

The generated `results.csv` contains:

| Column | Description |
|---|---|
| `Story ID` | Sample identifier |
| `Prediction` | Predicted class |
| `Rationale` | Explanation with retrieved narrative evidence |

The system provides evidence-grounded predictions to make the analysis more interpretable.

## Applications

- Story hallucination detection
- Narrative consistency verification
- Character backstory validation
- NLP-based factual consistency analysis
- Retrieval-augmented text verification

## Future Improvements

- Improve contradiction detection using calibrated NLI probabilities.
- Expand the retrieval pipeline with more advanced vector indexing.
- Improve handling of neutral and ambiguous statements.
- Introduce a more robust evaluation and threshold-tuning strategy.
- Add an interactive interface for uploading stories and analyzing claims.
- Extend the system to larger books and multi-document narratives.

## Project Report

For detailed methodology and implementation documentation, refer to the [Project Report](kaiwlya_gunjal_report.pdf).

## Author

**Kaiwlya Ajit Gunjal**

Computer Engineering | AI & Machine Learning

GitHub: [Kaiwlya19G](https://github.com/Kaiwlya19G)

---

*Developed as an NLP and AI research project focused on automated narrative consistency and contradiction detection.*
