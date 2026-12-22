"""
model_benchmark.py

ModelBenchmark trains, predicts and evaluates all the classifiers
on the SAME train/test split, and builds the comparison table.
"""

import time
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)


class ModelBenchmark:
    """Holds every model, trains them, and compares their results."""

    def __init__(self, random_state=42):
        self.random_state = random_state

        # 1. Logistic Regression: linear baseline, with and without scaling
        self.log_reg_unscaled = LogisticRegression(max_iter=1000)
        self.log_reg_scaled = LogisticRegression(max_iter=1000)

        # 2. KNN: distance based, two values of k
        self.knn_3 = KNeighborsClassifier(n_neighbors=3)
        self.knn_15 = KNeighborsClassifier(n_neighbors=15)

        # 3. Decision Tree: unpruned (can overfit) and depth-limited
        self.tree_full = DecisionTreeClassifier(random_state=random_state)
        self.tree_limited = DecisionTreeClassifier(max_depth=8, min_samples_leaf=10,
                                                   random_state=random_state)

        # 4. Random Forest: ensemble of many trees (bagging)
        self.forest = RandomForestClassifier(n_estimators=100, random_state=random_state,
                                             n_jobs=-1)

        # 5. Gradient Boosting (bonus): each new tree corrects the earlier trees
        self.boosting = GradientBoostingClassifier(random_state=random_state)

        self.rows = []          # one row of results per model
        self.matrices = {}      # confusion matrix of each model

    def evaluate(self, model_name, model, X_train, y_train, X_test, y_test):
        """Train one model, predict, and save its scores."""
        start = time.time()
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        seconds = time.time() - start

        # Logistic Regression: did it stop before converging?
        if hasattr(model, "n_iter_") and max(model.n_iter_) >= model.max_iter:
            print(f"  WARNING: {model_name} hit max_iter={model.max_iter} (did not fully converge)")

        self.rows.append({
            "Model": model_name,
            "Train Accuracy": accuracy_score(y_train, train_pred),
            "Test Accuracy": accuracy_score(y_test, test_pred),
            "Precision": precision_score(y_test, test_pred, pos_label=1, zero_division=0),
            "Recall": recall_score(y_test, test_pred, pos_label=1),
            "F1": f1_score(y_test, test_pred, pos_label=1),
            "F1 (macro)": f1_score(y_test, test_pred, average="macro"),
            "Gap (train-test)": accuracy_score(y_train, train_pred) - accuracy_score(y_test, test_pred),
            "Time (s)": seconds,
        })
        self.matrices[model_name] = confusion_matrix(y_test, test_pred)
        print(f"  {model_name}: done in {seconds:.1f}s")

    def run_all(self, data):
        """Train and evaluate every model on the same split from DataSetManager."""
        y_train = data.y_train
        y_test = data.y_test

        # Unscaled data: LR without scaling, and the tree models
        self.evaluate("Logistic Regression (no scaling)", self.log_reg_unscaled,
                      data.X_train_raw, y_train, data.X_test_raw, y_test)
        self.evaluate("Logistic Regression (scaled)", self.log_reg_scaled,
                      data.X_train_scaled, y_train, data.X_test_scaled, y_test)

        # KNN uses distances, so it gets the scaled data
        self.evaluate("KNN (k=3)", self.knn_3,
                      data.X_train_scaled, y_train, data.X_test_scaled, y_test)
        self.evaluate("KNN (k=15)", self.knn_15,
                      data.X_train_scaled, y_train, data.X_test_scaled, y_test)

        # Trees do not need scaling
        self.evaluate("Decision Tree (unpruned)", self.tree_full,
                      data.X_train_raw, y_train, data.X_test_raw, y_test)
        self.evaluate("Decision Tree (max_depth=8)", self.tree_limited,
                      data.X_train_raw, y_train, data.X_test_raw, y_test)
        self.evaluate("Random Forest", self.forest,
                      data.X_train_raw, y_train, data.X_test_raw, y_test)
        self.evaluate("Gradient Boosting", self.boosting,
                      data.X_train_raw, y_train, data.X_test_raw, y_test)

        print(f"  Unpruned tree depth: {self.tree_full.get_depth()}, "
              f"leaves: {self.tree_full.get_n_leaves()}")
        print(f"  Limited tree depth: {self.tree_limited.get_depth()}, "
              f"leaves: {self.tree_limited.get_n_leaves()}")

        self.results = pd.DataFrame(self.rows).round(4)
        return self.results

    def tree_depth_experiment(self, data, max_depth=20):
        """Train trees of depth 1..max_depth to see where overfitting starts."""
        depths = list(range(1, max_depth + 1))
        train_scores = []
        test_scores = []
        for depth in depths:
            tree = DecisionTreeClassifier(max_depth=depth, random_state=self.random_state)
            tree.fit(data.X_train_raw, data.y_train)
            train_scores.append(accuracy_score(data.y_train, tree.predict(data.X_train_raw)))
            test_scores.append(accuracy_score(data.y_test, tree.predict(data.X_test_raw)))
        return depths, train_scores, test_scores

    def top_features(self, feature_names, top_n=10):
        """Most important features according to the Random Forest."""
        importance = pd.Series(self.forest.feature_importances_, index=feature_names)
        return importance.sort_values(ascending=False).head(top_n)
