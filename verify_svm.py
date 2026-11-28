"""Check the own SMO-trained SVM against scikit-learn (verification only).

Trains scikit-learn's SVC (one-vs-rest, same standardised HOG features, C and
gamma) on the same augmented training set as train_compare.py and compares
its predictions with the saved model on the clean and degraded test sets.
Needs scikit-learn:  python -m pip install scikit-learn
Run after run_all.py:  python verify_svm.py
"""

import argparse
import pickle

import numpy as np
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

import train_compare as tc
from preprocess import augmented_copies
from project_utils import discover_dataset, stratified_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset_2026")
    parser.add_argument("--models", default="outputs/task_7/models/hog_classifiers.pkl")
    parser.add_argument("--offline-aug", default="affine+degrade")
    parser.add_argument("--seed", type=int, default=5411)
    args = parser.parse_args()

    train, test = stratified_split(discover_dataset(args.data_root), 0.75, args.seed)
    (raw_train, y_train), (raw_test, y_test) = tc.load_raw(train), tc.load_raw(test)
    copies = augmented_copies(raw_train, args.offline_aug)
    x_train = tc.extract_hog(tc.resize_all(np.concatenate([raw_train, copies])))
    y_train = np.tile(y_train, 1 + len(copies) // len(raw_train))
    sets = {"clean test": tc.extract_hog(tc.resize_all(raw_test)),
            "degraded test": tc.extract_hog(tc.resize_all(tc.degraded(raw_test, 200)))}

    with open(args.models, "rb") as handle:
        own = pickle.load(handle)["svm"]
    scale = lambda x: (x - own.mean_) / own.scale_
    reference = OneVsRestClassifier(SVC(C=own.c, gamma=own.gamma_, kernel=own.kernel, tol=1e-3, cache_size=2000), n_jobs=-1)
    reference.fit(scale(x_train), y_train)
    print(f"C = {own.c:g}, gamma = {own.gamma_:.6f}, {len(x_train)} training samples")
    for name, x in sets.items():
        ours, theirs = own.predict(x), reference.predict(scale(x))
        print(f"{name}: own {100 * (ours == y_test).mean():.2f} %, scikit-learn {100 * (theirs == y_test).mean():.2f} %, "
              f"agreement {100 * (ours == theirs).mean():.2f} %")


if __name__ == "__main__":
    main()
