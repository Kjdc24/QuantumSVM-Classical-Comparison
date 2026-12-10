"""Classical vs quantum-kernel vs hybrid SVM on the small and mid datasets.

Scaling and PCA are fitted on the training split only. The quantum kernel is
computed exactly from statevectors, which needs one circuit simulation per
sample instead of one per pair of samples.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from numpy import pi
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

DATA = Path(__file__).parent / "Data"
DATASETS = {
    "small": ("Heart Prediction Quantum Dataset.csv", "HeartDisease"),
    "mid": ("MLsheet - SRSno-avg.csv", "HAS ADHD"),
}
N_FEATURES = 6
PARAM_GRID = [
    {"kernel": ["linear"], "C": [0.1, 1, 10, 100]},
    {"kernel": ["rbf", "sigmoid"], "C": [0.1, 1, 10, 100],
     "gamma": ["scale", "auto", 0.01, 0.1, 1]},
    {"kernel": ["poly"], "C": [0.1, 1, 10, 100],
     "gamma": ["scale", "auto", 0.01, 0.1, 1], "degree": [2, 3, 4]},
]


def load_split(name):
    filename, target = DATASETS[name]
    df = pd.read_csv(DATA / filename)
    x_train, x_test, y_train, y_test = train_test_split(
        df.drop(columns=[target]).to_numpy(), df[target].to_numpy(),
        test_size=0.2, stratify=df[target], random_state=42)
    scaler = MinMaxScaler(feature_range=(0, 2 * pi))
    pca = PCA(n_components=N_FEATURES, random_state=42)
    x_train = pca.fit_transform(scaler.fit_transform(x_train))
    x_test = pca.transform(scaler.transform(x_test))
    return x_train, x_test, y_train, y_test


def tuned_svc():
    return GridSearchCV(SVC(), PARAM_GRID, cv=4, scoring="accuracy", n_jobs=-1)


def run(name):
    x_train, x_test, y_train, y_test = load_split(name)

    start = time.perf_counter()
    kernel = FidelityStatevectorKernel(
        feature_map=ZZFeatureMap(N_FEATURES, reps=2, entanglement="linear"))
    k_train = kernel.evaluate(x_train)
    k_test = kernel.evaluate(x_test, x_train)
    kernel_seconds = time.perf_counter() - start

    models = {
        "Classical SVM (grid search)": (tuned_svc(), x_train, x_test),
        "Quantum-kernel SVM (C=1)": (SVC(kernel="precomputed"), k_train, k_test),
        # Kernel matrix rows used as features for a second, tuned SVM.
        "Hybrid (grid search on kernel rows)": (tuned_svc(), k_train, k_test),
    }
    baseline = max(pd.Series(y_test).value_counts()) / len(y_test)
    print(f"\n{name}: {len(y_train)} train / {len(y_test)} test, "
          f"majority-class baseline {baseline:.1%}, kernel {kernel_seconds:.1f}s")
    for label, (model, train, test) in models.items():
        start = time.perf_counter()
        pred = model.fit(train, y_train).predict(test)
        print(f"  {label:<38} accuracy {accuracy_score(y_test, pred):.1%}  "
              f"F1 {f1_score(y_test, pred, average='weighted'):.3f}  "
              f"({time.perf_counter() - start:.1f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="small and/or mid (default: both)")
    names = parser.parse_args().datasets or list(DATASETS)
    if unknown := set(names) - set(DATASETS):
        parser.error(f"unknown dataset: {', '.join(unknown)}")
    for dataset in names:
        run(dataset)
