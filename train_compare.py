"""Task 7: deterministic 75/25 split; CNN vs non-CNN (HOG + SVM / MLP / SOM)."""

import argparse
import itertools
import json
import os
import pickle
import platform
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import CharacterCNN, MLPClassifier, OneVsRestSVM, SOMClassifier, hog_descriptor
from preprocess import augmented_copy, degrade
from project_utils import (
    LABELS,
    Timer,
    classification_metrics,
    confusion_matrix,
    discover_dataset,
    ensure_dir,
    load_gray,
    resize_gray,
    save_split_manifest,
    set_seed,
    stratified_split,
    use_figure_style,
    write_json,
)

use_figure_style()


def load_raw(samples):
    """Read every 128x128 image once; all methods reuse the arrays."""
    images = np.stack([load_gray(path) for path, _ in samples])
    labels = np.asarray([LABELS.index(label) for _, label in samples], dtype=np.int64)
    return images, labels


def resize_all(images, size=32):
    return np.stack([resize_gray(image, size) for image in images])


def degraded(images, seed):
    rng = np.random.default_rng(seed)
    return np.stack([degrade(image, rng) for image in images])


def to_tensor(images, device):
    # Same scaling as ToTensor + Normalize((0.5,), (0.5,)): white -> 1, black -> -1.
    return torch.from_numpy(images[:, None].astype(np.float32) / 127.5 - 1.0).to(device)


def random_affine(images, degrees=8.0, translate=0.08, scale=(0.9, 1.1)):
    """Batched random rotation/translation/scaling on the GPU, white fill."""
    n = images.shape[0]
    device = images.device
    angle = (torch.rand(n, device=device) * 2 - 1) * np.deg2rad(degrees)
    factor = torch.empty(n, device=device).uniform_(*scale)
    # affine_grid uses coordinates in [-1, 1], so a shift of f image widths is 2f.
    shift = (torch.rand(n, 2, device=device) * 2 - 1) * 2 * translate
    cos, sin = torch.cos(angle) / factor, torch.sin(angle) / factor
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    # Shift white (1) to 0 so zero padding becomes a white fill.
    return F.grid_sample(images - 1.0, grid, mode="nearest", padding_mode="zeros", align_corners=False) + 1.0


def evaluate_cnn(model, images, labels, batch_size):
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            logits.append(model(images[start : start + batch_size]))
    logits = torch.cat(logits)
    loss = float(F.cross_entropy(logits, labels).item())
    return loss, labels.cpu().numpy(), logits.argmax(dim=1).cpu().numpy()


def train_cnn(train_data, test_data, epochs, batch_size, learning_rate, augment, device, verbose=True):
    x_train, y_train = to_tensor(train_data[0], device), torch.from_numpy(train_data[1]).long().to(device)
    x_test, y_test = to_tensor(test_data[0], device), torch.from_numpy(test_data[1]).long().to(device)
    model = CharacterCNN(len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_loss": [], "test_accuracy": []}
    with Timer() as timer:
        for epoch in range(epochs):
            model.train()
            running = torch.zeros((), device=device)
            order = torch.randperm(len(x_train), device=device)
            for start in range(0, len(order), batch_size):
                index = order[start : start + batch_size]
                images, labels = x_train[index], y_train[index]
                if augment:
                    images = random_affine(images)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                running += loss.detach() * len(labels)
            scheduler.step()
            test_loss, truth, prediction = evaluate_cnn(model, x_test, y_test, batch_size)
            history["train_loss"].append(float(running.item()) / len(x_train))
            history["test_loss"].append(test_loss)
            history["test_accuracy"].append(float((truth == prediction).mean()))
            if verbose:
                print(f"CNN epoch {epoch + 1:02d}/{epochs}: train_loss={history['train_loss'][-1]:.4f}, test_acc={history['test_accuracy'][-1]:.4f}")
    _, truth, prediction = evaluate_cnn(model, x_test, y_test, batch_size)
    return model, history, truth, prediction, timer.seconds


def extract_hog(images):
    return np.stack([hog_descriptor(image) for image in images])


def validation_split(labels, fraction, seed):
    """Stratified hold-out inside the training set, used only for model selection."""
    rng = np.random.default_rng(seed)
    fit_idx, val_idx = [], []
    for k in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == k))
        n_val = int(round(fraction * len(idx)))
        val_idx.extend(idx[:n_val])
        fit_idx.extend(idx[n_val:])
    return np.asarray(fit_idx), np.asarray(val_idx)


def select_svm(x_fit, y_fit, x_val, x_dval, y_val, c_values, gamma_scales):
    """Grid search over C and gamma.

    The degraded validation set is the primary criterion because, in the
    sensitivity study, it tracked target-line accuracy (Spearman 0.81) far
    better than clean validation (0.17); clean validation breaks ties.
    """
    rows = []
    for c, scale in itertools.product(c_values, gamma_scales):
        gamma = scale / x_fit.shape[1]
        svm = OneVsRestSVM(c, gamma).fit(x_fit, y_fit, len(LABELS))
        val = float((svm.predict(x_val) == y_val).mean())
        dval = float((svm.predict(x_dval) == y_val).mean())
        rows.append({"C": c, "gamma_scale": scale, "gamma": gamma, "val_accuracy": val, "degraded_val_accuracy": dval, "support_vectors": len(svm.support_vectors_)})
        print(f"SVM C={c:<6g} gamma={scale:g}/d: val={val:.4f}, degraded_val={dval:.4f}, SV={len(svm.support_vectors_)}")
    # Remaining ties go to the smaller C (wider margin) and smaller gamma (smoother boundary).
    best = max(rows, key=lambda r: (r["degraded_val_accuracy"], r["val_accuracy"], -r["C"], -r["gamma_scale"]))
    return best, rows


def score(y_true, prediction):
    matrix = confusion_matrix(y_true, prediction, len(LABELS))
    return classification_metrics(matrix), matrix


def evaluate_classifier(name, model, x_train, y_train, x_test, x_dtest, y_test):
    with Timer() as fit_timer:
        model.fit(x_train, y_train, len(LABELS))
    with Timer() as inference_timer:
        prediction = model.predict(x_test)
    metrics, matrix = score(y_test, prediction)
    metrics["degraded_test_accuracy"] = float((model.predict(x_dtest) == y_test).mean())
    metrics.update({"training_seconds": fit_timer.seconds, "test_inference_seconds": inference_timer.seconds})
    print(f"{name}: test_acc={metrics['accuracy']:.4f}, degraded_test_acc={metrics['degraded_test_accuracy']:.4f}, fit={fit_timer.seconds:.2f}s")
    return metrics, matrix


def plot_confusions(matrices, path):
    """Confusion matrices of one or several methods ({title: matrix}) side by side.

    Correct counts are blue; errors have their own orange scale, shared by all
    panels, because one or two mistakes are invisible on a scale that ends at
    the 254 images of a class.
    """
    n, single = len(LABELS), len(matrices) == 1
    worst = max(1, max(int((m - np.diag(np.diag(m))).max()) for m in matrices.values()))
    blues, oranges = plt.get_cmap("Blues"), plt.get_cmap("Oranges")
    # Print size: one panel is half the A4 text width, four panels fill it.
    fig, axes = plt.subplots(1, len(matrices), figsize=(3.1, 3.0) if single else (7.2, 2.3), squeeze=False)
    for k, (ax, (title, matrix)) in enumerate(zip(axes[0], matrices.items())):
        image = np.ones((n, n, 3))
        for i in range(n):
            for j in range(n):
                count = int(matrix[i, j])
                if i == j:
                    image[i, j] = blues(0.3 + 0.65 * count / max(1, matrix[i].sum()))[:3]
                elif count:
                    image[i, j] = oranges(0.18 + 0.5 * count / worst)[:3]
                if count:
                    ax.text(j, i, str(count), ha="center", va="center", fontsize=8 if single else 6.3,
                            color="white" if i == j else "#7c2d12", weight="normal" if i == j else "bold")
        ax.imshow(image)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(LABELS, fontsize=8 if single else 7.5)
        ax.set_yticklabels(LABELS if single or k == 0 else [], fontsize=8 if single else 7.5)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="#d9d8d4", linewidth=0.5)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Predicted", fontsize=8.5)
        if single or k == 0:
            ax.set_ylabel("True", fontsize=8.5)
        accuracy = 100 * np.trace(matrix) / matrix.sum()
        ax.set_title(title if single else f"({chr(97 + k)}) {title}, {accuracy:.2f} %", fontsize=9)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_experiment(args):
    set_seed(args.seed)
    output = ensure_dir(args.output_dir)
    model_dir = ensure_dir(output / "models")
    samples = discover_dataset(args.data_root)
    train, test = stratified_split(samples, 0.75, args.seed)
    save_split_manifest(output / "split_manifest.csv", train, test, args.data_root)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Dataset: {len(train)} train / {len(test)} test; device={device}")
    with Timer() as load_timer:
        (raw_train, y_train), (raw_test, y_test) = load_raw(train), load_raw(test)
    with Timer() as augment_timer:
        # Offline copies (one per mode) of every training image; the degraded
        # test set is only evaluated, never trained on.
        modes = [] if args.offline_aug == "none" else args.offline_aug.split("+")
        copies = [augmented_copy(raw_train, mode) for mode in modes]
        fit_idx, val_idx = validation_split(y_train, 0.2, args.seed)
        images = {
            "train": resize_all(np.concatenate([raw_train, *copies])),
            "fit": resize_all(np.concatenate([raw_train[fit_idx], *[c[fit_idx] for c in copies]])),
            "val": resize_all(raw_train[val_idx]),
            "dval": resize_all(degraded(raw_train[val_idx], 100)),
            "test": resize_all(raw_test),
            "dtest": resize_all(degraded(raw_test, 200)),
        }
        y_aug = np.tile(y_train, 1 + len(modes))
        y_fit = np.tile(y_train[fit_idx], 1 + len(modes))
    print(f"Loaded images in {load_timer.seconds:.1f} s; offline augmentation '{args.offline_aug}' "
          f"({len(images['train'])} training images) in {augment_timer.seconds:.1f} s")

    cnn, history, y_true_cnn, y_pred_cnn, cnn_seconds = train_cnn(
        (images["train"], y_aug), (images["test"], y_test), args.epochs, args.batch_size, args.learning_rate, not args.no_augmentation, device
    )
    cnn_metrics, cnn_matrix = score(y_true_cnn, y_pred_cnn)
    _, _, dtest_pred = evaluate_cnn(cnn, to_tensor(images["dtest"], device), torch.from_numpy(y_test).to(device), args.batch_size)
    cnn_metrics["degraded_test_accuracy"] = float((dtest_pred == y_test).mean())
    cnn_metrics.update({"training_seconds": cnn_seconds, "epochs": args.epochs, "learning_rate": args.learning_rate, "batch_size": args.batch_size,
                        "device": str(device), "online_affine": not args.no_augmentation})
    print(f"CNN: test_acc={cnn_metrics['accuracy']:.4f}, degraded_test_acc={cnn_metrics['degraded_test_accuracy']:.4f}")
    torch.save({"state_dict": cnn.cpu().state_dict(), "labels": LABELS, "image_size": 32}, model_dir / "cnn.pt")

    with Timer() as feature_timer:
        hog = {name: extract_hog(array) for name, array in images.items()}
    x_train, x_test = hog["train"], hog["test"]
    print(f"HOG features: {x_train.shape[1]} dimensions in {feature_timer.seconds:.1f} s")

    with Timer() as selection_timer:
        best, grid = select_svm(hog["fit"], y_fit, hog["val"], hog["dval"], y_train[val_idx], args.svm_c, args.svm_gamma_scale)
    print(f"Selected C={best['C']:g}, gamma={best['gamma_scale']:g}/d")
    non_cnn = {
        "svm": (OneVsRestSVM(best["C"], best["gamma"]), "HOG + SVM (RBF, one-vs-rest)"),
        "mlp": (MLPClassifier(seed=args.seed), "HOG + MLP"),
        "som": (SOMClassifier(seed=args.seed), "HOG + SOM"),
    }
    non_cnn_metrics = {}
    matrices = {"CNN": cnn_matrix}
    for key, (model, title) in non_cnn.items():
        metrics, matrix = evaluate_classifier(title, model, x_train, y_aug, x_test, hog["dtest"], y_test)
        metrics["feature_extraction_seconds"] = feature_timer.seconds
        metrics["feature_dimension"] = int(x_train.shape[1])
        non_cnn_metrics[key] = metrics
        matrices[title.split(" (")[0]] = matrix
        plot_confusions({title.split(" (")[0]: matrix}, output / f"confusion_hog_{key}.png")
    non_cnn_metrics["svm"].update({
        "C": best["C"], "gamma": best["gamma"], "support_vectors": len(non_cnn["svm"][0].support_vectors_),
        "smo_iterations": non_cnn["svm"][0].iterations_, "selection_seconds": selection_timer.seconds, "selection_grid": grid,
    })
    non_cnn_metrics["mlp"].update({"hidden": non_cnn["mlp"][0].hidden, "epochs": non_cnn["mlp"][0].epochs})
    non_cnn_metrics["som"].update({"grid": [non_cnn["som"][0].rows, non_cnn["som"][0].cols], "labelled_neurons": len(non_cnn["som"][0].labels_), "training_purity": non_cnn["som"][0].purity_})
    with (model_dir / "hog_classifiers.pkl").open("wb") as handle:
        pickle.dump({key: model for key, (model, _) in non_cnn.items()}, handle)

    plot_confusions({"CNN": cnn_matrix}, output / "confusion_cnn.png")
    plot_confusions(matrices, output / "confusion_matrices.png")
    epochs = np.arange(1, args.epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    axes[0].plot(epochs, history["train_loss"], label="train", color="#2a78d6")
    axes[0].plot(epochs, history["test_loss"], label="test", color="#eb6834")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="CNN loss")
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, 100 * np.asarray(history["test_accuracy"]), marker="o", ms=3, color="#eb6834")
    axes[1].axhline(99, color="#a3a29d", lw=0.8, ls="--")
    axes[1].set(xlabel="Epoch", ylabel="Test accuracy (%)", ylim=(95, 100.2), title="CNN test accuracy")
    for ax in axes:
        ax.grid(color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=300)
    plt.close(fig)

    metrics = {
        "split": {"seed": args.seed, "train_fraction": 0.75, "train_count": len(train), "test_count": len(test), "per_class_train": len(train) // len(LABELS), "per_class_test": len(test) // len(LABELS)},
        "image_loading_seconds": load_timer.seconds,
        "offline_augmentation": {"modes": args.offline_aug, "training_images": int(len(images["train"])), "seconds": augment_timer.seconds},
        "cnn": cnn_metrics,
        **{f"hog_{key}": value for key, value in non_cnn_metrics.items()},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }
    write_json(output / "metrics.json", metrics)
    write_json(output / "training_history.json", history)
    summary = {
        name: {"test": value["accuracy"], "degraded_test": value["degraded_test_accuracy"]}
        for name, value in {"cnn": cnn_metrics, **{f"hog_{key}": v for key, v in non_cnn_metrics.items()}}.items()
    }
    print(json.dumps(summary, indent=2))
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset_2026")
    parser.add_argument("--output-dir", default="outputs/task_7")
    parser.add_argument("--seed", type=int, default=5411)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--offline-aug", default="affine+degrade", help="'none' or '+'-joined modes from: affine, thickness, degrade")
    parser.add_argument("--svm-c", type=float, nargs="+", default=[1, 10, 100])
    parser.add_argument("--svm-gamma-scale", type=float, nargs="+", default=[0.25, 0.5, 1], help="gamma = scale / feature dimension")
    parser.add_argument("--no-augmentation", action="store_true", help="disable the CNN's online random affine")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
