"""
main.py

Runs the full project on all 3 datasets:
load -> inspect -> EDA plots -> split -> preprocess -> train 8 models
-> evaluate -> plots -> save results table.

Put the CSV files in the data/ folder first (see README.md).
"""

import os
import sys
import pandas as pd
from dataset_manager import DataSetManager
from visualizer import Visualizer
from model_benchmark import ModelBenchmark


class Tee:
    """Prints to the screen AND saves the same text to outputs/run_log.txt."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.screen = sys.stdout

    def write(self, text):
        self.screen.write(text)
        self.file.write(text)

    def flush(self):
        self.screen.flush()
        self.file.flush()


def run_project(data, class_names):
    """Run every step of the project for one dataset."""
    if not os.path.exists(data.path):
        print(f"\n[{data.name}] File not found: {data.path} -> skipping this dataset.")
        return None

    plots = Visualizer(data.name)

    # Step 1-2: load, clean, inspect
    data.load()
    data.inspect()

    # Step 2: EDA plots (3 required + more)
    plots.plot_class_balance(data.df, data.target_col, class_names)
    top_features = plots.plot_correlation(data.df, data.target_col, top_n=10)
    plots.plot_feature_distributions(data.df, data.target_col, top_features, class_names)

    # Step 3: split + preprocessing (fit on train only)
    data.split(test_size=0.2)
    data.preprocess()

    # Step 4: train and evaluate all models on the same split
    bench = ModelBenchmark(random_state=42)
    results = bench.run_all(data)

    print(f"\n===== Results: {data.name} =====")
    print(results.to_string(index=False))

    # One figure with the 5 main models' confusion matrices
    matrices = [
        bench.matrices["Logistic Regression (scaled)"],
        bench.matrices["KNN (k=15)"],
        bench.matrices["Decision Tree (unpruned)"],
        bench.matrices["Random Forest"],
        bench.matrices["Gradient Boosting"],
    ]
    titles = ["Logistic Regression (scaled)", "KNN (k=15)",
              "Decision Tree (unpruned)", "Random Forest", "Gradient Boosting"]
    plots.plot_confusion_matrices(matrices, titles, class_names)

    plots.plot_model_comparison(results)
    plots.plot_train_vs_test(results)

    depths, train_scores, test_scores = bench.tree_depth_experiment(data)
    plots.plot_tree_depth(depths, train_scores, test_scores)

    # Random Forest feature importance (for the report)
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in data.feature_names]
    print("\nTop 10 features (Random Forest):")
    print(bench.top_features(clean_names).round(4).to_string())

    # Save the table for the report
    os.makedirs("outputs", exist_ok=True)
    results.insert(0, "Dataset", data.name)
    results.to_csv(f"outputs/results_{data.name}.csv", index=False)
    print(f"  saved outputs/results_{data.name}.csv")
    return results


if __name__ == "__main__":
    # Work inside this file's folder, so it runs from any terminal location
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    os.makedirs("outputs", exist_ok=True)
    sys.stdout = Tee("outputs/run_log.txt")

    # Dataset 1: Network Intrusion Detection (CSE-CIC-IDS2018), one daily file
    intrusion = DataSetManager(
        name="intrusion",
        path="data/02-14-2018.csv",
        target_col="Label",
        negative_label="Benign",
        drop_cols=["Timestamp", "Flow ID", "Src IP", "Src Port", "Dst IP"],
        cat_cols=["Protocol"],
        sample_size=50000,
    )

    # Dataset 2: Web Page Phishing Detection
    phishing = DataSetManager(
        name="phishing",
        path="data/dataset_phishing.csv",
        target_col="status",
        negative_label="legitimate",
        drop_cols=["url"],
    )

    # Dataset 3: Android Malware (Drebin, 215 features)
    android = DataSetManager(
        name="android",
        path="data/drebin-215-dataset-5560malware-9476-benign.csv",
        target_col="class",
        negative_label="B",
    )

    results_1 = run_project(intrusion, ["Benign", "Malicious"])
    results_2 = run_project(phishing, ["Legitimate", "Phishing"])
    results_3 = run_project(android, ["Benign", "Malware"])

    # One combined table of all datasets
    all_results = [r for r in [results_1, results_2, results_3] if r is not None]
    if all_results:
        summary = pd.concat(all_results, ignore_index=True)
        summary.to_csv("outputs/results_all_datasets.csv", index=False)
        print("\nSaved outputs/results_all_datasets.csv")
