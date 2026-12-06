"""
Evaluation pipeline for LLM-based sentiment
and multi-label topic classification.
"""

import re
from pathlib import Path

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

GROUND_TRUTH_FILE = (
    BASE_DIR / "evaluation" / "ground_truth.xlsx"
)

PREDICTION_FILE = (
    BASE_DIR / "outputs" / "sample_output.xlsx"
)

REPORT_FILE = (
    BASE_DIR / "evaluation" / "evaluation_results.xlsx"
)

ALLOWED_TOPICS = {
    "product_quality",
    "delivery",
    "pricing",
    "customer_service",
    "packaging",
    "battery",
    "performance",
    "refund",
    "returns",
    "usability",
    "general_satisfaction",
    "other"
}

ALLOWED_SENTIMENTS = {
    "Positive", "Negative", "Neutral"
}


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def normalize_review(value):

    if pd.isna(value):
        raise ValueError("Missing review text")

    text = re.sub(r"\s+", " ", str(value))

    return text.strip().casefold()


def parse_topics(value):

    if pd.isna(value):
        return set()

    return {
        topic.strip().lower()
        for topic in str(value).split(",")
        if topic.strip()
    }


def safe_divide(numerator, denominator):

    return numerator / denominator if denominator else 0.0


def calculate_f1(precision, recall):

    return safe_divide(
        2 * precision * recall,
        precision + recall
    )


# ==========================================
# 3. LOAD AND MATCH DATA
# ==========================================

def load_evaluation_data():

    truth = pd.read_excel(GROUND_TRUTH_FILE)
    predictions = pd.read_excel(PREDICTION_FILE)

    truth.columns = truth.columns.str.strip()
    predictions.columns = predictions.columns.str.strip()

    required_truth = {
        "Review",
        "Expected_Sentiment",
        "Expected_Topics"
    }

    required_predictions = {
        "Review", "Sentiment", "Topic", "Status"
    }

    if not required_truth.issubset(truth.columns):
        raise ValueError(
            "Ground truth columns are missing."
        )

    if not required_predictions.issubset(
        predictions.columns
    ):
        raise ValueError(
            "Prediction columns are missing."
        )

    truth = truth[list(required_truth)].copy()

    predictions = predictions[
        ["Review", "Sentiment", "Topic", "Status"]
    ].copy()

    truth["_review_key"] = (
        truth["Review"].apply(normalize_review)
    )

    predictions["_review_key"] = (
        predictions["Review"].apply(normalize_review)
    )

    if truth["_review_key"].duplicated().any():
        raise ValueError(
            "Duplicate reviews in ground truth."
        )

    if predictions["_review_key"].duplicated().any():
        raise ValueError(
            "Duplicate reviews in predictions."
        )

    merged = truth.merge(
        predictions.drop(columns=["Review"]),
        on="_review_key",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    unmatched = merged[
        merged["_merge"] != "both"
    ]

    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} reviews do not match "
            "between ground truth and predictions."
        )

    if merged.empty:
        raise ValueError("No reviews to evaluate.")

    return merged


# ==========================================
# 4. ROW-LEVEL EVALUATION
# ==========================================

def evaluate_predictions(df):

    results = []

    for _, row in df.iterrows():

        expected_sentiment = str(
            row["Expected_Sentiment"]
        ).strip()

        predicted_sentiment = str(
            row["Sentiment"]
        ).strip()

        expected_topics = parse_topics(
            row["Expected_Topics"]
        )

        predicted_topics = parse_topics(
            row["Topic"]
        )

        success = row["Status"] == "SUCCESS"

        if expected_sentiment not in ALLOWED_SENTIMENTS:
            raise ValueError("Invalid ground-truth sentiment")

        if not expected_topics or (
            expected_topics - ALLOWED_TOPICS
        ):
            raise ValueError("Invalid ground-truth topics")

        if not success:
            predicted_topics = set()

        tp = len(
            expected_topics & predicted_topics
        )

        fp = len(
            predicted_topics - expected_topics
        )

        fn = len(
            expected_topics - predicted_topics
        )

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = calculate_f1(precision, recall)

        sentiment_correct = (
            success
            and expected_sentiment == predicted_sentiment
        )

        topic_correct = (
            success
            and expected_topics == predicted_topics
        )

        results.append({

            "Review": row["Review"],

            "Expected_Sentiment": expected_sentiment,

            "Predicted_Sentiment": predicted_sentiment,

            "Sentiment_Correct": int(sentiment_correct),

            "Expected_Topics": ",".join(
                sorted(expected_topics)
            ),

            "Predicted_Topics": ",".join(
                sorted(predicted_topics)
            ),

            "Topic_Exact_Match": int(topic_correct),

            "Missing_Topics": ",".join(
                sorted(expected_topics - predicted_topics)
            ),

            "Extra_Topics": ",".join(
                sorted(predicted_topics - expected_topics)
            ),

            "TP": tp,
            "FP": fp,
            "FN": fn,

            "Precision": precision,
            "Recall": recall,
            "F1": f1,

            "Status": row["Status"]

        })

    return pd.DataFrame(results)


# ==========================================
# 5. AGGREGATE METRICS
# ==========================================

def calculate_metrics(results):

    total = len(results)

    successful = int(
        (results["Status"] == "SUCCESS").sum()
    )

    sentiment_accuracy = (
        results["Sentiment_Correct"].mean()
    )

    topic_accuracy = (
        results["Topic_Exact_Match"].mean()
    )

    tp = int(results["TP"].sum())
    fp = int(results["FP"].sum())
    fn = int(results["FN"].sum())

    micro_precision = safe_divide(tp, tp + fp)

    micro_recall = safe_divide(tp, tp + fn)

    micro_f1 = calculate_f1(
        micro_precision,
        micro_recall
    )

    # Average metrics across individual reviews
    samples_precision = results["Precision"].mean()
    samples_recall = results["Recall"].mean()
    samples_f1 = results["F1"].mean()

    # Macro metrics across supported topic labels
    label_scores = []

    for label in sorted(ALLOWED_TOPICS):

        expected = results["Expected_Topics"].apply(
            lambda x: label in parse_topics(x)
        )

        predicted = results["Predicted_Topics"].apply(
            lambda x: label in parse_topics(x)
        )

        if not expected.any() and not predicted.any():
            continue

        label_tp = int((expected & predicted).sum())

        label_fp = int((~expected & predicted).sum())

        label_fn = int((expected & ~predicted).sum())

        p = safe_divide(label_tp, label_tp + label_fp)

        r = safe_divide(label_tp, label_tp + label_fn)

        label_scores.append(
            (p, r, calculate_f1(p, r))
        )

    labels_count = len(label_scores)

    macro_precision = safe_divide(
        sum(x[0] for x in label_scores), labels_count
    )

    macro_recall = safe_divide(
        sum(x[1] for x in label_scores), labels_count
    )

    macro_f1 = safe_divide(
        sum(x[2] for x in label_scores), labels_count
    )

    return {

        "Total Reviews": total,

        "Successful Classifications": successful,

        "Failed Classifications": total - successful,

        "Processing Success Rate (%)": round(
            safe_divide(successful, total) * 100, 2
        ),

        "Sentiment Accuracy (%)": round(
            sentiment_accuracy * 100, 2
        ),

        "Topic Exact Match Accuracy (%)": round(
            topic_accuracy * 100, 2
        ),

        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,

        "Micro Precision": round(micro_precision, 4),

        "Micro Recall": round(micro_recall, 4),

        "Micro F1": round(micro_f1, 4),

        "Macro Precision": round(macro_precision, 4),

        "Macro Recall": round(macro_recall, 4),

        "Macro F1": round(macro_f1, 4),

        "Samples Precision": round(samples_precision, 4),

        "Samples Recall": round(samples_recall, 4),

        "Samples F1": round(samples_f1, 4),

        "Topic Labels Evaluated": labels_count

    }


# ==========================================
# 6. GENERATE EVALUATION REPORT
# ==========================================

def save_report(results, metrics):

    summary = pd.DataFrame(
        list(metrics.items()),
        columns=["Metric", "Value"]
    )

    errors = results[
        (results["Sentiment_Correct"] == 0)
        | (results["Topic_Exact_Match"] == 0)
    ]

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with pd.ExcelWriter(
        REPORT_FILE,
        engine="openpyxl"
    ) as writer:

        summary.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        results.to_excel(
            writer,
            sheet_name="Detailed_Results",
            index=False
        )

        errors.to_excel(
            writer,
            sheet_name="Error_Analysis",
            index=False
        )

    print("\nReport saved to:", REPORT_FILE)


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

def main():

    print("Loading evaluation datasets...")

    data = load_evaluation_data()

    results = evaluate_predictions(data)

    metrics = calculate_metrics(results)

    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)

    for metric, value in metrics.items():

        print(f"{metric}: {value}")

    print("=" * 50)

    save_report(results, metrics)


if __name__ == "__main__":

    main()
