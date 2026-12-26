#Made By Fares Hisham
import json
import os
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

try:
    from gensim.models import Word2Vec
except ImportError:
    Word2Vec = None

from preprocess import tokenize_text

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SRC_DIR, "..", "data")
RESULTS_DIR = os.path.join(SRC_DIR, "..", "results")
CLASS_LABELS = ["deadline", "decision", "request", "chatter"]


def load_jsonl(file_path):
    with open(file_path, encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


class Word2VecClassifier:
    def __init__(self, vector_size=100):
        self.vector_size = vector_size

    def fit(self, texts, labels):
        tokenized_sentences = [tokenize_text(text) for text in texts]
        self.word2vec_model = Word2Vec(
            tokenized_sentences,
            vector_size=self.vector_size,
            window=5,
            min_count=1,
            sg=1,
            epochs=30,
            seed=42,
            workers=1,
        )
        self.classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.classifier.fit(self.compute_average_vectors(texts), labels)
        return self

    def compute_average_vectors(self, texts):
        feature_matrix = np.zeros((len(texts), self.vector_size))
        for row_index, text in enumerate(texts):
            word_vectors = [
                self.word2vec_model.wv[token]
                for token in tokenize_text(text)
                if token in self.word2vec_model.wv
            ]
            if word_vectors:
                feature_matrix[row_index] = np.mean(word_vectors, axis=0)
        return feature_matrix

    def predict(self, texts):
        return self.classifier.predict(self.compute_average_vectors(texts))


def train_classifiers(training_rows):
    texts = [row["text"] for row in training_rows]
    labels = [row["label"] for row in training_rows]
    classifiers = {
        "BoW + LogisticRegression": make_pipeline(
            CountVectorizer(ngram_range=(1, 2), min_df=2),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "TF-IDF + LogisticRegression": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
    }
    if Word2Vec is not None:
        classifiers["word2vec average + LogisticRegression"] = Word2VecClassifier()

    for model_name, model in classifiers.items():
        start_time = time.time()
        model.fit(texts, labels)
        elapsed_seconds = time.time() - start_time
        print(f"trained {model_name} in {elapsed_seconds:.2f}s")
    return classifiers


def evaluate_classifiers(classifiers, test_rows):
    texts = [row["text"] for row in test_rows]
    true_labels = [row["label"] for row in test_rows]
    evaluation_rows = []
    for model_name, model in classifiers.items():
        predicted_labels = model.predict(texts)
        evaluation_rows.append({
            "model": model_name,
            "accuracy": accuracy_score(true_labels, predicted_labels),
            "macro_f1": f1_score(true_labels, predicted_labels, average="macro"),
            "per_class_f1": f1_score(
                true_labels, predicted_labels, average=None, labels=CLASS_LABELS
            ).tolist(),
            "report": classification_report(
                true_labels, predicted_labels, labels=CLASS_LABELS, output_dict=True, zero_division=0
            ),
            "predictions": list(predicted_labels),
        })
    return evaluation_rows


def compute_accuracy_interval(true_labels, predicted_labels, bootstrap_samples=1000, seed=42):
    random_generator = np.random.default_rng(seed)
    true_array = np.array(true_labels)
    predicted_array = np.array(predicted_labels)
    sample_count = len(true_array)
    scores = []
    for _ in range(bootstrap_samples):
        indices = random_generator.integers(0, sample_count, sample_count)
        scores.append(accuracy_score(true_array[indices], predicted_array[indices]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    training_rows = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    test_rows = load_jsonl(os.path.join(DATA_DIR, "test.jsonl"))
    classifiers = train_classifiers(training_rows)
    for result in evaluate_classifiers(classifiers, test_rows):
        print(f"{result['model']:40s} acc={result['accuracy']:.3f}  macro-F1={result['macro_f1']:.3f}")
    model_output_path = os.path.join(RESULTS_DIR, "model.joblib")
    joblib.dump(classifiers["TF-IDF + LogisticRegression"], model_output_path)
    print("saved results/model.joblib")


if __name__ == "__main__":
    main()
