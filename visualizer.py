import os
import matplotlib
matplotlib.use("Agg")   # save graphs as pictures without opening windows
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


class Visualizer:
    """Draws all the graphs of one dataset and saves them in figures/<name>/."""

    def __init__(self, name):
        self.name = name
        self.folder = "figures/" + name
        os.makedirs(self.folder, exist_ok=True)

    def _save(self, fig, file_name):
        """Save the graph as a picture and close it."""
        fig.tight_layout()
        fig.savefig(self.folder + "/" + file_name, dpi=150)
        plt.close(fig)
        print("  saved", self.folder + "/" + file_name)

    # ---------- graphs of the data ----------

    def plot_class_balance(self, df, target_col, class_names):
        """Bar graph: how many rows each class has."""
        counts = df[target_col].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(class_names, counts, color=["blue", "red"])
        ax.bar_label(bars)
        ax.margins(y=0.1)
        ax.set_ylabel("Number of rows")
        ax.set_title("Class balance")
        self._save(fig, "1_class_balance.png")

    def plot_correlation(self, df, target_col, top_n=10):
        """Heatmap: the features that are most related to the target."""
        corr = df.corr(numeric_only=True)
        related = corr[target_col].abs().sort_values(ascending=False)
        names = list(related.index[:top_n + 1])     # the target is first, then the top features

        fig, ax = plt.subplots(figsize=(10, 8))
        image = ax.imshow(df[names].corr(), cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(image)
        ax.set_xticks(range(len(names)), names, rotation=90)
        ax.set_yticks(range(len(names)), names)
        ax.set_title("Features most related to the target")
        self._save(fig, "2_correlation_heatmap.png")
        return names[1:]

    def plot_feature_distributions(self, df, target_col, features, class_names):
        """4 graphs: how the top 4 features differ between the two classes."""
        safe = df[df[target_col] == 0]
        danger = df[df[target_col] == 1]

        fig, axes = plt.subplots(2, 2, figsize=(8, 6))
        axes = axes.flatten()
        for i in range(4):
            column = features[i]
            if df[column].nunique() <= 2:           # yes/no feature: percent of rows with 1
                percent = [safe[column].mean() * 100, danger[column].mean() * 100]
                axes[i].bar(class_names, percent, color=["blue", "red"])
                axes[i].set_ylabel("% of rows with value 1")
            else:                                   # number feature: box plot
                axes[i].boxplot([safe[column].dropna(), danger[column].dropna()], showfliers=False)
                axes[i].set_xticks([1, 2], class_names)
            axes[i].set_title(column)
        self._save(fig, "3_feature_distributions.png")

    # ---------- graphs of the models ----------

    def plot_confusion_matrices(self, matrices, titles, class_names):
        """5 graphs: the confusion matrix of each main model."""
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        axes = axes.flatten()
        for i in range(5):
            display = ConfusionMatrixDisplay(matrices[i], display_labels=class_names)
            display.plot(ax=axes[i], cmap="Blues", colorbar=False)
            axes[i].set_title(titles[i])
        axes[5].axis("off")                         # the 6th place is empty
        self._save(fig, "4_confusion_matrices.png")

    def plot_model_comparison(self, results):
        """4 graphs: accuracy, precision, recall and F1 of every model."""
        scores = ["Test Accuracy", "Precision", "Recall", "F1"]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes = axes.flatten()
        for i in range(4):
            bars = axes[i].barh(results["Model"], results[scores[i]], color="green")
            axes[i].bar_label(bars)
            axes[i].set_xlim(0, 1.2)
            axes[i].set_title(scores[i])
        self._save(fig, "5_model_comparison.png")

    def plot_train_vs_test(self, results):
        """Bar graph: a big gap between train and test means overfitting."""
        fig, ax = plt.subplots(figsize=(10, 7))
        results.plot(x="Model", y=["Train Accuracy", "Test Accuracy"], kind="bar", ax=ax)
        ax.set_ylabel("Accuracy")
        ax.set_title("Train vs test accuracy")
        ax.legend(loc="lower right")
        self._save(fig, "6_train_vs_test.png")

    def plot_tree_depth(self, depths, train_scores, test_scores):
        """Line graph: accuracy as the Decision Tree gets deeper."""
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(depths, train_scores, "o-", label="Train accuracy")
        ax.plot(depths, test_scores, "o-", label="Test accuracy")
        ax.set_xlabel("Depth of the tree")
        ax.set_ylabel("Accuracy")
        ax.set_title("Decision Tree depth and accuracy")
        ax.legend()
        self._save(fig, "7_tree_depth.png")
