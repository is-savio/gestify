import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA = Path(__file__).parent / "dataset.csv"

df = pd.read_csv(DATA)
ALL_COLS = [c for c in df.columns if c not in ("label", "session")]   # 63 columns
XY_COLS = [c for c in ALL_COLS if not c.startswith("z")]              # 42 columns


def get_cols(use_z):
    return ALL_COLS if use_z else XY_COLS


def make_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=0, n_jobs=-1),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10, class_weight="balanced", probability=True, random_state=0)),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=0)),
    }


def compare():
    """Leave-one-session-out: train on every other session, test on the held-out one."""
    sessions = sorted(df["session"].unique())
    print("sessions:", sessions)
    results = []

    for use_z in (False, True):
        cols = get_cols(use_z)
        for name in make_models():
            for test_s in sessions:
                train = df[df["session"] != test_s]
                test = df[df["session"] == test_s]
                model = make_models()[name]                  # fresh, untrained copy
                model.fit(train[cols], train["label"])
                train_acc = accuracy_score(train["label"], model.predict(train[cols]))
                test_acc = accuracy_score(test["label"], model.predict(test[cols]))
                results.append((name, "with z" if use_z else "no z", test_s, train_acc, test_acc))

    res = pd.DataFrame(results, columns=["model", "features", "test_session", "train_acc", "test_acc"])
    print("\n", res.round(3).to_string(index=False))
    print("\nMean test accuracy:\n",
          res.groupby(["model", "features"])["test_acc"].mean().round(3))


def detail(name, use_z):
    """Confusion matrix and per-class report, train on first session, test on the next."""
    sessions = sorted(df["session"].unique())
    cols = get_cols(use_z)
    train = df[df["session"] == sessions[0]]
    test = df[df["session"] == sessions[1]]
    model = make_models()[name]
    model.fit(train[cols], train["label"])
    pred = model.predict(test[cols])
    labels = sorted(df["label"].unique())
    print(f"\n{name}, use_z={use_z}: train={sessions[0]} test={sessions[1]}")
    print(classification_report(test["label"], pred, digits=3))
    print("labels:", labels)
    print(confusion_matrix(test["label"], pred, labels=labels))   # rows=true, cols=predicted


def save(name, use_z):
    """Train on ALL sessions and save the final model."""
    cols = get_cols(use_z)
    model = make_models()[name]
    model.fit(df[cols], df["label"])
    out = Path(__file__).parent / "gesture_model.joblib"
    joblib.dump({"model": model, "use_z": use_z, "classes": list(model.classes_)}, out)
    print("saved", out, "| classes:", list(model.classes_))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--detail", choices=["RandomForest", "SVM", "MLP"])
    p.add_argument("--save", choices=["RandomForest", "SVM", "MLP"])
    p.add_argument("--use_z", action="store_true")
    a = p.parse_args()

    if a.detail:
        detail(a.detail, a.use_z)
    elif a.save:
        save(a.save, a.use_z)
    else:
        compare()