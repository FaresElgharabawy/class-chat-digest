#Made By Ai
import datetime as dt
import json
import os

from sklearn.metrics import confusion_matrix

from classify import CLASS_LABELS, compute_accuracy_interval, evaluate_classifiers, load_jsonl, train_classifiers
from dates import resolve_datetime

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SRC_DIR, "..", "data")
RESULTS_DIR = os.path.join(SRC_DIR, "..", "results")


def evaluate_date_resolution():
    date_test_rows = load_jsonl(os.path.join(DATA_DIR, "date_tests.jsonl"))
    correct_dates = 0
    correct_times = 0
    expected_time_count = 0
    for row in date_test_rows:
        resolution = resolve_datetime(row["text"], dt.datetime.fromisoformat(row["ts"]))
        if resolution["date"] == row["gold_date"]:
            correct_dates += 1
        if row["gold_time"]:
            expected_time_count += 1
            if resolution["time"] == row["gold_time"]:
                correct_times += 1
    return {
        "total": len(date_test_rows),
        "right_date": correct_dates,
        "with_time": expected_time_count,
        "right_time": correct_times,
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    training_rows = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    test_rows = load_jsonl(os.path.join(DATA_DIR, "test.jsonl"))
    stress_rows = load_jsonl(os.path.join(DATA_DIR, "stress.jsonl"))
    true_labels = [row["label"] for row in test_rows]

    classifiers = train_classifiers(training_rows)
    model_results = evaluate_classifiers(classifiers, test_rows)
    stress_results = evaluate_classifiers(classifiers, stress_rows)
    date_results = evaluate_date_resolution()

    lines = [
        "# Class Chat Digest - results",
        "",
        "## 1. Message classification (160 hand-written test messages)",
        "",
        "| model | accuracy | 95% CI | macro F1 | deadline | decision | request | chatter |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in model_results:
        lower_bound, upper_bound = compute_accuracy_interval(true_labels, result["predictions"])
        per_class_text = " | ".join(f"{score:.2f}" for score in result["per_class_f1"])
        lines.append(
            f"| {result['model']} | {result['accuracy']:.3f} | "
            f"{lower_bound:.3f}-{upper_bound:.3f} | {result['macro_f1']:.3f} | {per_class_text} |"
        )

    best_result = max(model_results, key=lambda result: result["macro_f1"])
    matrix = confusion_matrix(true_labels, best_result["predictions"], labels=CLASS_LABELS)
    lines += [
        "",
        f"Confusion matrix (**{best_result['model']}**):",
        "",
        "| true \\ pred | " + " | ".join(CLASS_LABELS) + " |",
        "|---|" + "---|" * len(CLASS_LABELS),
    ]
    for label_index, label_name in enumerate(CLASS_LABELS):
        lines.append(f"| {label_name} | " + " | ".join(map(str, matrix[label_index])) + " |")

    lines += [
        "",
        "## 1b. Stress test (40 Arabizi / noisy messages)",
        "",
        "| model | accuracy | macro F1 |",
        "|---|---|---|",
    ]
    lines += [
        f"| {result['model']} | {result['accuracy']:.3f} | {result['macro_f1']:.3f} |"
        for result in stress_results
    ]

    lines += [
        "",
        "## 2. Date resolution",
        "",
        f"- Date correct: **{date_results['right_date']}/{date_results['total']}**",
        f"- Time correct: **{date_results['right_time']}/{date_results['with_time']}**",
        "",
    ]

    with open(os.path.join(RESULTS_DIR, "results.md"), "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines))
    summary_payload = {
        "classification": [
            {key: result[key] for key in ("model", "accuracy", "macro_f1")}
            for result in model_results
        ],
        "dates": date_results,
    }
    with open(os.path.join(RESULTS_DIR, "results.json"), "w", encoding="utf-8") as json_file:
        json.dump(summary_payload, json_file, ensure_ascii=False, indent=2)

    print(
        f"Done: test={best_result['accuracy']:.3f}, "
        f"dates={date_results['right_date']}/{date_results['total']}, "
        f"times={date_results['right_time']}/{date_results['with_time']}"
    )


if __name__ == "__main__":
    main()
