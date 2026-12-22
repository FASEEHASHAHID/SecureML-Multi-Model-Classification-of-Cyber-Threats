# Multi-Model Classification & Comparative Analysis

Compares Logistic Regression, KNN, Decision Tree and Random Forest on 3 security datasets.

## 1. Get the data

Download each dataset from Kaggle and put the CSV files in the `data/` folder with these names:

| Dataset | Kaggle page | File to put in `data/` |
|---|---|---|
| Network Intrusion (CSE-CIC-IDS2018) | https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv | `02-14-2018.csv` (one daily file) |
| Web Phishing | https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset | `dataset_phishing.csv` |
| Android Malware | https://www.kaggle.com/datasets/shashwatwork/android-malware-dataset-for-machine-learning | `drebin-215-dataset-5560malware-9476-benign.csv` |

If you use a different IDS day, change `path` in `main.py`.

## 2. Install and run

```
pip install -r requirements.txt
python main.py
```

Or open `demo_notebook.ipynb` and run all cells.

## 3. What you get

- `figures/<dataset>/` : 7 plots per dataset
  1. class balance
  2. correlation heatmap (top 10 features)
  3. feature distributions by class (2x2)
  4. confusion matrices of the 4 models (one figure, 2x2)
  5. model comparison: accuracy, precision, recall, F1 (one figure, 2x2)
  6. train vs test accuracy (overfitting check)
  7. decision tree depth vs accuracy
- `outputs/results_<dataset>.csv` and `outputs/results_all_datasets.csv` : the comparison tables

## 4. Files

| File | Class | Job |
|---|---|---|
| `dataset_manager.py` | `DataSetManager` | load, clean, inspect, split, preprocess (no leakage) |
| `visualizer.py` | `Visualizer` | all plots, saved to `figures/` |
| `model_benchmark.py` | `ModelBenchmark` | train, predict, evaluate all models |
| `main.py` | - | runs everything for the 3 datasets |
| `demo_notebook.ipynb` | - | step-by-step demo |
