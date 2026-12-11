
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/Employee dataset.csv")

# Remove unnecessary columns
df = df.drop(
    ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"],
    axis=1
)

# Separate input and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Identify column types
numerical_columns = X.select_dtypes(include=["number"]).columns
categorical_columns = X.select_dtypes(include=["object", "str"]).columns

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ],
    remainder="passthrough"
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define three models
models = {
    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ]),

    "Random Forest with SMOTE": ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ]),

    "Balanced Random Forest": ImbPipeline([
        ("preprocessor", preprocessor),
        ("classifier", BalancedRandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ])
}

results = []

# Train and compare models
for name, model in models.items():
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Attrition Precision": report["Yes"]["precision"],
        "Attrition Recall": report["Yes"]["recall"],
        "Attrition F1-score": report["Yes"]["f1-score"]
    })

    # Save improved models separately.
    # Do not overwrite the existing dashboard model.
    if name == "Random Forest with SMOTE":
        joblib.dump(model, "models/smote_model.pkl")

    elif name == "Balanced Random Forest":
        joblib.dump(model, "models/balanced_rf_model.pkl")

# Display comparison
comparison = pd.DataFrame(results)
comparison.to_csv("models/model_comparison.csv", index=False)

print("\n\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nComparison saved successfully!")
