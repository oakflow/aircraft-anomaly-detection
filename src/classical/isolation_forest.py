import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score

# Project folder and the folder where the results are saved
ROOT = Path(__file__).resolve().parents[2]
FEATURE_SET = 'v1'
FEATURES_DIR = ROOT / "data" / "processed" / FEATURE_SET
OUTPUT_DIR = ROOT / "results" / "isolation_forest"
OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

# Load the features: training is all normal, validation has labels (0 = normal, 1 = anomaly)
train_df = pd.read_csv(FEATURES_DIR / "training_features.csv")
valid_df = pd.read_csv(FEATURES_DIR / "validation_features.csv")

# Separate the features from the id and the label (the model must never see the label)
X_train = train_df.drop(columns = ["seq_id"])
X_valid = valid_df.drop(columns = ["seq_id", "anomaly"])
y_valid = valid_df["anomaly"].to_numpy()
seq_valid = valid_df["seq_id"].to_numpy() 

# Column positions of the two flags used by the rule
constant_column = list(X_valid.columns).index("is_constant")
stuck_column = list(X_valid.columns).index("is_stuck") 

# Fill the empty values with the training medians (28 flat validation signals have empty features)
imputer = SimpleImputer(strategy = "median")
X_train = imputer.fit_transform(X_train)
X_valid = imputer.transform(X_valid) 

# Split the labelled data into a tune half and a test half (same split as the SVM model)
X_tune, X_test, y_tune, y_test, seq_tune, seq_test = train_test_split(
    X_valid, y_valid, seq_valid, test_size = 0.5, stratify = y_valid, random_state = 42)

# Train an Isolation Forest on normal recordings only (no scaling needed, trees split one feature at a time)
# n_estimators: number of trees. max_samples: recordings used per tree.
# contamination: share of training recordings the model treats as anomalies.
def training(X_train, n_estimators, max_samples, contamination):
    model = IsolationForest(
        n_estimators = n_estimators,
        max_samples = max_samples,
        contamination = contamination,
        random_state = 42)
    model.fit(X_train)
    return model

# Change the model output (1 = normal, -1 = anomaly) to our labels (0 = normal, 1 = anomaly)
# With use_rule = True, a constant or stuck recording is always an anomaly
def predict_labels(model, X, use_rule):
    raw_predictions = model.predict(X)
    predictions = (raw_predictions == -1).astype(int)
    if use_rule:
        flagged = (X[:, constant_column] == 1) | (X[:, stuck_column] == 1)
        predictions[flagged] = 1
    return predictions

# Anomaly score: the sign is flipped so a higher score means more anomalous
def anomaly_scores(model, X):
    return -model.decision_function(X)

# 5-fold cross validation: split the training data and the tune half into 5 parts each
# Each fold trains on 4 training parts and is scored on 1 tune part (same folds as the SVM model)
train_folds = KFold(n_splits = 5, shuffle = True, random_state = 42)
tune_folds = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
train_parts = list(train_folds.split(X_train))
tune_parts = list(tune_folds.split(X_tune, y_tune))

# Grid search: try every combination, and average the F1 of the 5 folds
# The rule is off here because it does not depend on the settings
records = []
for n_estimators in [100, 200]:
    for max_samples in [256, 512, 1024]:
        for contamination in ["auto", 0.05]:
            fold_f1 = []
            for fold in range(5):
                train_index = train_parts[fold][0]
                tune_index = tune_parts[fold][1]
                model = training(X_train[train_index], n_estimators, max_samples, contamination)
                fold_pred = predict_labels(model, X_tune[tune_index], use_rule = False)
                fold_f1.append(f1_score(y_tune[tune_index], fold_pred, zero_division = 0))
            records.append({
                "n_estimators": n_estimators,
                "max_samples": max_samples,
                "contamination": contamination,
                "mean_f1": np.mean(fold_f1),
                "std_f1": np.std(fold_f1)})

results = pd.DataFrame(records)
results = results.sort_values("mean_f1", ascending = False)
print("5-fold cross-validation results")
print(results.round(3).to_string(index = False))

# Train the final model on all the training data with the best settings
best = results.iloc[0]
print("\nBest settings: n_estimators =", best["n_estimators"],
      ", max_samples =", best["max_samples"],
      ", contamination =", best["contamination"])
final_model = training(X_train, int(best["n_estimators"]), int(best["max_samples"]), best["contamination"])

# Test once on the test half, without the rule and with the rule
test_scores = anomaly_scores(final_model, X_test)
test_pred_no_rule = predict_labels(final_model, X_test, use_rule = False)
test_pred_rule = predict_labels(final_model, X_test, use_rule = True) 

# Simple baselines (Lecture 7): always predict normal, and guess at random
majority_pred = np.full_like(y_test, 0)
rng = np.random.default_rng(42)
random_pred = rng.integers(0, 2, size = len(y_test))

# Print the results on the test half (anomaly = positive class)
print("\nFinal results on the test half")
for name, pred in [("Majority baseline", majority_pred),
                   ("Random baseline", random_pred),
                   ("Isolation Forest without the rule", test_pred_no_rule),
                   ("Isolation Forest with the rule", test_pred_rule)]:
    cm = confusion_matrix(y_test, pred, labels = [0, 1])
    print("\n" + name)
    print("  Accuracy  :", round(np.mean(pred == y_test), 3))
    print("  Precision :", round(precision_score(y_test, pred, zero_division = 0), 3))
    print("  Recall    :", round(recall_score(y_test, pred, zero_division = 0), 3))
    print("  F1        :", round(f1_score(y_test, pred, zero_division = 0), 3))
    print("  Normal kept normal / wrongly flagged :", cm[0, 0], "/", cm[0, 1])
    print("  Anomalies missed / found             :", cm[1, 0], "/", cm[1, 1])

# ROC-AUC and PR-AUC use the score, with and without the rule
print("\nIsolation Forest ROC-AUC :", round(roc_auc_score(y_test, test_scores), 3))
print("Isolation Forest PR-AUC  :", round(average_precision_score(y_test, test_scores), 3))

flagged = (X_test[:, constant_column] == 1) | (X_test[:, stuck_column] == 1)
rule_scores = test_scores.copy()
rule_scores[flagged] = rule_scores.max() + 1
print("Isolation Forest ROC-AUC with the rule :", round(roc_auc_score(y_test, rule_scores), 3))
print("Isolation Forest PR-AUC with the rule  :", round(average_precision_score(y_test, rule_scores), 3))

# Save the results in the team format: seq_id, anomaly, score, prediction, split
tune_scores = anomaly_scores(final_model, X_tune)
for file_name, use_rule in [("isolation_forest_results_no_rule.csv", False),
                            ("isolation_forest_results_rule.csv", True)]:
    tune_output = pd.DataFrame({
        "seq_id": seq_tune,
        "anomaly": y_tune,
        "score": tune_scores,
        "prediction": predict_labels(final_model, X_tune, use_rule),
        "split": "tune"})
    test_output = pd.DataFrame({
        "seq_id": seq_test,
        "anomaly": y_test,
        "score": test_scores,
        "prediction": predict_labels(final_model, X_test, use_rule),
        "split": "test"})
    output = pd.concat([tune_output, test_output])
    output.to_csv(OUTPUT_DIR / file_name, index = False)

# Save the confusion matrix figures for the report
for file_name, title, pred in [("isolation_forest_confusion_matrix_no_rule.png", "Isolation Forest without the rule", test_pred_no_rule),
                               ("isolation_forest_confusion_matrix_rule.png", "Isolation Forest with the rule", test_pred_rule)]:
    cm = confusion_matrix(y_test, pred, labels = [0, 1])
    ConfusionMatrixDisplay(cm, display_labels = ["Normal", "Anomaly"]).plot(cmap = "Blues")
    plt.title(title + " (test half)")
    plt.savefig(OUTPUT_DIR / file_name, dpi = 300, bbox_inches = "tight")
    plt.close()

print("\nSaved the CSV files and figures in", OUTPUT_DIR)