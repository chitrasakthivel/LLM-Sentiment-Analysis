# LLM-Based Sentiment Analysis and Topic Classification

A local Generative AI application that automatically
classifies customer reviews by sentiment and multiple
business-related topics using Ollama, Gemma 3:1B,
and Pydantic structured outputs.

## Project Overview

Customer feedback often contains valuable information
about product quality, pricing, delivery, customer
service, and other business aspects.

Manually reviewing large volumes of customer feedback
can be time-consuming and inconsistent.

This project demonstrates how a local Large Language
Model can transform unstructured customer reviews
into structured, machine-readable classifications.

## Business Objectives

- Automate customer review classification.
- Identify sentiment and relevant business topics.
- Reduce repetitive manual review analysis.
- Generate structured outputs for downstream analytics.
- Evaluate classification quality using ground truth.

## Key Features

- Local LLM inference using Ollama.
- Gemma 3:1B language model.
- Positive, Negative and Neutral sentiment classification.
- Multi-label classification across 12 topic categories.
- Few-shot prompt engineering.
- Pydantic JSON schema validation.
- Review normalisation and duplicate removal.
- Duplicate topic removal.
- Configurable command-line arguments.
- Processing status and error tracking.
- Excel-based input and output.
- Automated evaluation and error analysis.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Ollama | Local LLM inference |
| Gemma 3:1B | Language model |
| Pydantic | Structured output validation |
| Pandas | Data preprocessing |
| Openpyxl | Excel processing |
| NumPy | Pandas dependency |
| Argparse | Command-line configuration |
| Logging | Application monitoring |

## System Architecture

```mermaid
flowchart TD
    A[Excel Customer Reviews] --> B[Data Ingestion]
    B --> C[Data Cleaning and Deduplication]
    C --> D[Prompt Construction]
    D --> E[Ollama API]
    E --> F[Gemma 3:1B]
    F --> G[Pydantic Validation]
    G --> H[Excel Prediction Output]
    H --> I[Evaluation Engine]
    J[Ground Truth Dataset] --> I
    I --> K[Evaluation Report]
```

## Supported Sentiments

- Positive
- Negative
- Neutral

## Supported Topic Categories

- product_quality
- delivery
- pricing
- customer_service
- packaging
- battery
- performance
- refund
- returns
- usability
- general_satisfaction
- other

## Example

Input:

"Amazing quality, totally worth the price."

Expected structured response:

```json
{
  "sentiment": "Positive",
  "topics": [
    "product_quality",
    "pricing"
  ]
}
```

## Project Structure

```text
llm-sentiment-analysis/
├── data/
│   └── sample_reviews.xlsx
├── evaluation/
│   ├── evaluate.py
│   ├── ground_truth.xlsx
│   └── evaluation_results.xlsx
├── outputs/
│   └── sample_output.xlsx
├── sentiment_analysis.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

## Prerequisites

- Python 3.14.7 (tested version)
- Ollama
- Gemma 3:1B
- Git

### Clone the repository

```bash
git clone https://github.com/chitrasakthivel/llm-sentiment-analysis.git
cd llm-sentiment-analysis
```

### Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Download the model

```bash
ollama pull gemma3:1b
```

Ensure that the Ollama service is running locally.

## Usage

Process the complete sample dataset:

```bash
python sentiment_analysis.py
```

Process the first five unique reviews:

```bash
python sentiment_analysis.py --limit 5
```

Use a custom input file:

```bash
python sentiment_analysis.py --input data/sample_reviews.xlsx
```

View available options:

```bash
python sentiment_analysis.py --help
```

## Automated Evaluation

Run:

```bash
python evaluation/evaluate.py
```

The evaluation script compares model predictions
against manually annotated ground-truth labels.

The generated evaluation report includes:

- Summary metrics
- Detailed classification results
- Missing and extra topics
- Error analysis

## Baseline Evaluation Results

Model: Gemma 3:1B

Evaluation date: December 6, 2026

Dataset: 16 synthetic reviews, including one duplicate.

Unique reviews evaluated: 15

| Metric | Result |
|---|---:|
| Processing Success Rate | 100.00% |
| Sentiment Accuracy | 100.00% |
| Topic Exact Match Accuracy | 86.67% |
| Micro Precision | 94.44% |
| Micro Recall | 89.47% |
| Micro F1-score | 91.89% |
| Macro Precision | 96.97% |
| Macro Recall | 92.42% |
| Macro F1-score | 93.33% |
| Samples F1-score | 91.11% |
| True Positives | 17 |
| False Positives | 1 |
| False Negatives | 2 |

Macro metrics were calculated across 11 topic
categories present in expected or predicted labels.

## Execution Performance

| Metric | Result |
|---|---:|
| Reviews Processed | 15 |
| Successful Classifications | 15 |
| Failed Classifications | 0 |
| Total Execution Time | 17.88 seconds |
| Average Processing Time | 1.19 seconds |

Execution performance depends on hardware,
model configuration and model loading state.

## Engineering Decisions

### Why Ollama?

Ollama supports running language models locally
without requiring a cloud LLM API for inference.

### Why Pydantic?

Pydantic validates the response structure and
restricts predictions to supported sentiment
and topic categories.

### Why Multi-Label Classification?

A single customer review may discuss multiple
business aspects, such as product quality and pricing.

### Why Automated Evaluation?

Structured output validation does not guarantee
semantic correctness. Automated evaluation measures
prediction quality against expected labels.

## Limitations

- The evaluation dataset contains only 15 unique reviews.
- Some reviews resemble the prompt examples.
- The dataset is synthetic and is not representative
  of all real-world customer feedback.
- The model may miss topics or confuse related categories.
- Schema validation does not guarantee prediction accuracy.
- Results are baseline measurements, not production-level
  performance guarantees.

## Future Enhancements

- Larger independent evaluation dataset.
- Comparison with higher-capacity language models.
- Per-topic performance analysis.
- Automated regression testing.
- Retry and recovery mechanisms.
- REST API using FastAPI.
- Interactive Streamlit interface.

## Author

Chitra Sakthivel

Application Support Engineer |
Generative AI and RAG Developer

[LinkedIn](https://www.linkedin.com/in/chitrasakthivel/)

[GitHub](https://github.com/chitrasakthivel)

---

Developed as an independent Generative AI portfolio
project using synthetic customer review data.
