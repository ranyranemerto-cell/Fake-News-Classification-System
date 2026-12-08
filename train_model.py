# ============================================================
# FAKE NEWS CLASSIFICATION SYSTEM
# Group-Aware Model Training and Evaluation
# Approximately 60% Training / 20% Validation / 20% Testing
# ============================================================

import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ------------------------------------------------------------
# 1. LOAD CLEANED DATASET
# ------------------------------------------------------------

print("\n======================================")
print("     FAKE NEWS MODEL TRAINING")
print("======================================")

df = pd.read_csv("WELFake_Cleaned.csv")

print("\nDataset loaded")
print("Dataset shape:", df.shape)

required_columns = ["title", "text", "label", "group_id"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# ------------------------------------------------------------
# 2. PREPARE INPUT FEATURES AND TARGET
# ------------------------------------------------------------

df["content"] = (
    df["title"].fillna("").astype(str)
    + " "
    + df["text"].fillna("").astype(str)
)

X = df["content"]
y = df["label"]
groups = df["group_id"]

print("\nInput features: News Title and Text")
print("Target variable: label")
print("Grouping variable: group_id")

print("\nLabel distribution:")
print(y.value_counts())

if set(y.unique()) != {0, 1}:
    raise ValueError("Expected labels 0 and 1.")

class_labels = [0, 1]
class_names = ["REAL", "FAKE"]

# ------------------------------------------------------------
# 3. GROUP-AWARE DATASET SPLITTING
# ------------------------------------------------------------

print("\nPerforming group-aware dataset splitting...")

splitter_1 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter_1.split(X, y, groups)
)

X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]
groups_test = groups.iloc[test_idx]

splitter_2 = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    splitter_2.split(
        X_train_val,
        y_train_val,
        groups_train_val
    )
)

X_train = X_train_val.iloc[train_idx]
y_train = y_train_val.iloc[train_idx]
groups_train = groups_train_val.iloc[train_idx]

X_val = X_train_val.iloc[val_idx]
y_val = y_train_val.iloc[val_idx]
groups_val = groups_train_val.iloc[val_idx]

print("\nDataset successfully split!")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nUnique groups per dataset:")
print("Training groups:", groups_train.nunique())
print("Validation groups:", groups_val.nunique())
print("Testing groups:", groups_test.nunique())

# Verify group separation

train_group_set = set(groups_train)
val_group_set = set(groups_val)
test_group_set = set(groups_test)

assert train_group_set.isdisjoint(val_group_set)
assert train_group_set.isdisjoint(test_group_set)
assert val_group_set.isdisjoint(test_group_set)

print("\nGROUP SEPARATION VERIFIED!")
print("No shared group IDs across datasets.")

# ------------------------------------------------------------
# 4. TF-IDF VECTORIZATION
# ------------------------------------------------------------

print("\nApplying TF-IDF Vectorization...")

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF vectorization completed!")
print("Training matrix:", X_train_tfidf.shape)
print("Validation matrix:", X_val_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)

# ------------------------------------------------------------
# 5. NEAR-DUPLICATE DIAGNOSTIC AND REVIEW REPORT
# ------------------------------------------------------------

print("\nChecking possible near-duplicates...")

review_records = []

def check_near_duplicates(
    reference_matrix,
    comparison_matrix,
    reference_data,
    comparison_data,
    dataset_name
):

    max_sims = []
    batch_size = 250

    for i in range(0, comparison_matrix.shape[0], batch_size):

        batch = comparison_matrix[i:i + batch_size]

        similarities = (batch @ reference_matrix.T).toarray()

        for row_index, scores in enumerate(similarities):

            best_index = scores.argmax()
            best_score = float(scores[best_index])

            max_sims.append(best_score)

            if best_score >= 0.80:

                comparison_row = comparison_data.iloc[i + row_index]
                training_row = reference_data.iloc[best_index]

                review_records.append({
                    "Dataset": dataset_name,
                    "Similarity": round(best_score, 4),

                    "Comparison_Title": comparison_row["title"],
                    "Training_Match_Title": training_row["title"],

                    "Comparison_Text": comparison_row["text"],
                    "Training_Match_Text": training_row["text"],

                    "Comparison_Label": comparison_row["label"],
                    "Training_Match_Label": training_row["label"],

                    "Comparison_Row_Index": comparison_row["row_index"],
                    "Training_Match_Row_Index": training_row["row_index"]
                })

    max_sims = np.array(max_sims)

    print(f"\n{dataset_name} Near-Duplicate Results:")

    for threshold in (0.80, 0.90, 0.95):

        flagged = (max_sims >= threshold).sum()
        percentage = flagged / len(max_sims) * 100

        print(
            f"Similarity >= {threshold:.2f}: "
            f"{flagged} articles ({percentage:.2f}%)"
        )

    print("Highest similarity score:", round(max_sims.max(), 4))

    return max_sims


# Prepare actual article information.
# The row order matches the corresponding TF-IDF matrices.

train_data = df.loc[X_train.index, ["title", "text", "label"]].copy()
train_data["row_index"] = train_data.index
train_data = train_data.reset_index(drop=True)

validation_data = df.loc[X_val.index, ["title", "text", "label"]].copy()
validation_data["row_index"] = validation_data.index
validation_data = validation_data.reset_index(drop=True)

test_data = df.loc[X_test.index, ["title", "text", "label"]].copy()
test_data["row_index"] = test_data.index
test_data = test_data.reset_index(drop=True)


# Compare validation articles against training articles.

validation_similarities = check_near_duplicates(
    X_train_tfidf,
    X_val_tfidf,
    train_data,
    validation_data,
    "VALIDATION"
)


# Compare test articles against training articles.

test_similarities = check_near_duplicates(
    X_train_tfidf,
    X_test_tfidf,
    train_data,
    test_data,
    "TEST"
)


# Save possible matches for manual review.

review_df = pd.DataFrame(review_records)

review_df = review_df.sort_values(
    by="Similarity",
    ascending=False
)

review_df.to_csv(
    "near_duplicate_review.csv",
    index=False
)

print("\nNear-duplicate review report saved!")
print("File: near_duplicate_review.csv")
print("Flagged comparisons:", len(review_df))

print(
    "\nReminder: Similarity flags require manual review. "
    "They do not automatically prove data leakage."
)

# ------------------------------------------------------------
# 6. INITIALIZE MACHINE LEARNING MODELS
# ------------------------------------------------------------

models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

results = []
trained_models = {}

# ------------------------------------------------------------
# 7. TRAIN AND EVALUATE USING VALIDATION SET
# ------------------------------------------------------------

for model_name, model in models.items():

    print("\n======================================")
    print("Training:", model_name)
    print("======================================")
#y
    model.fit(X_train_tfidf, y_train)

    y_val_pred = model.predict(X_val_tfidf)

    accuracy = accuracy_score(y_val, y_val_pred)

    precision = precision_score(
        y_val,
        y_val_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        average="macro",
        zero_division=0
    )

    print("\nValidation Performance:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    trained_models[model_name] = model

# ------------------------------------------------------------
# 8. COMPARE MODELS USING VALIDATION RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n======================================")
print("       VALIDATION MODEL COMPARISON")
print("======================================")

print(results_df.to_string(index=False))

# ------------------------------------------------------------
# 9. SELECT BEST MODEL USING VALIDATION F1
# ------------------------------------------------------------

best_model_name = results_df.sort_values(
    by="F1-Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nSelected Best Model:", best_model_name)

# ------------------------------------------------------------
# 10. FINAL EVALUATION USING TEST SET
# ------------------------------------------------------------

print("\n======================================")
print("       FINAL TEST EVALUATION")
print("======================================")

y_test_pred = best_model.predict(X_test_tfidf)

test_accuracy = accuracy_score(y_test, y_test_pred)

test_precision = precision_score(
    y_test,
    y_test_pred,
    average="macro",
    zero_division=0
)

test_recall = recall_score(
    y_test,
    y_test_pred,
    average="macro",
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    y_test_pred,
    average="macro",
    zero_division=0
)

print(f"\nBest Model: {best_model_name}")
print(f"Test Accuracy:  {test_accuracy:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall:    {test_recall:.4f}")
print(f"Test F1-Score:  {test_f1:.4f}")

print("\nFinal Classification Report:")

print(
    classification_report(
        y_test,
        y_test_pred,
        labels=class_labels,
        target_names=class_names,
        zero_division=0
    )
)

cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=class_labels
)

print("Final Confusion Matrix:")
print(cm)

# ------------------------------------------------------------
# 11. SAVE BEST MODEL AND VECTORIZER
# ------------------------------------------------------------

joblib.dump(best_model, "fake_news_model.joblib")
joblib.dump(tfidf, "tfidf_vectorizer.joblib")

print("\n======================================")
print("       MODEL SAVING COMPLETED")
print("======================================")

print("Saved model: fake_news_model.joblib")
print("Saved vectorizer: tfidf_vectorizer.joblib")

# ------------------------------------------------------------
# 12. SAVE METRICS FOR THE APP
# ------------------------------------------------------------

metrics = {
    "best_model": best_model_name,

    "comparison": results_df.round(4).to_dict(
        orient="records"
    ),

    "confusion_matrix": cm.tolist(),

    "train_size": len(X_train),
    "validation_size": len(X_val),
    "test_size": len(X_test),

    "train_groups": int(groups_train.nunique()),
    "validation_groups": int(groups_val.nunique()),
    "test_groups": int(groups_test.nunique()),

    "test_performance": {
        "accuracy": round(test_accuracy, 4),
        "precision": round(test_precision, 4),
        "recall": round(test_recall, 4),
        "f1_score": round(test_f1, 4)
    }
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved metrics: metrics.json")
print("\nModel training and evaluation completed!")
