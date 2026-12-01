"""Distill the six-layer Banking77 teacher into a fixed-catalog linear classifier."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import softmax

from .intent import datasets, encoder, scores

RUN = Path("runs/distill")


def banking():
    _, train, val, test = next(datasets())
    held = {" ".join(s.lower().split()) for s, _ in val + test}
    train = [(s, y) for s, y in train if " ".join(s.lower().split()) not in held]
    return train, val, test


def teacher_logits(train):
    encode = encoder(tiny=True)
    with np.load("models/tiny/banking77.npz") as head:
        names = head["names"].tolist()
        options, _ = encode([s.replace("_", " ") for s in names])
        options = (options - head["option_mean"]) / head["option_scale"]
        vectors, _ = encode([s for s, _ in train])
        vectors = (vectors - head["mean"]) / head["scale"]
        return names, np.asarray(scores(head, vectors, options))


def matrix(rows, bins):
    from .student import feature_counts

    indptr = [0]
    cols, vals = [], []
    for text, _ in rows:
        counts = feature_counts(text, bins)
        cols.extend(counts.keys())
        vals.extend(counts.values())
        indptr.append(len(cols))
    return sparse.csr_matrix(
        (np.sqrt(vals), cols, indptr), shape=(len(rows), bins), dtype=np.float32
    )


def fit(x, val, y, yval, teacher, mix):
    from scipy.optimize import minimize

    n, bins = x.shape
    classes = teacher.shape[1]
    temperature = 3.0
    soft = softmax(teacher / temperature, axis=1)
    targets = np.eye(classes, dtype=np.float32)[y]
    best = (float("inf"), None)
    xt = x.T.tocsr()

    def loss(theta):
        w = theta.reshape(-1, classes).astype(np.float32)
        logits = x @ w[:-1] + w[-1]
        probs = softmax(logits, axis=1)
        smooth = softmax(logits / temperature, axis=1)
        eps = 1e-30
        hard_loss = -np.log(probs[np.arange(n), y] + eps).mean()
        soft_loss = -np.sum(soft * np.log(smooth + eps)) / n
        error = (
            (1 - mix) * (probs - targets) + mix * temperature * (smooth - soft)
        ) / n
        reg = 2e-6
        obj = (
            (1 - mix) * hard_loss
            + mix * temperature**2 * soft_loss
            + reg / 2 * np.sum(w[:-1] ** 2)
        )
        grad = np.vstack([xt @ error + reg * w[:-1], error.sum(0)])
        return float(obj), grad.ravel().astype(float)

    def select(theta):
        nonlocal best
        w = theta.reshape(-1, classes).astype(np.float32)
        prob = softmax(val @ w[:-1] + w[-1], axis=1)
        nll = -np.log(prob[np.arange(len(yval)), yval] + 1e-30).mean()
        if nll < best[0]:
            best = (float(nll), w)

    minimize(
        loss,
        np.zeros((bins + 1) * classes),
        jac=True,
        method="L-BFGS-B",
        callback=select,
        options={"maxiter": 75, "ftol": 0, "gtol": 0, "maxcor": 5},
    )
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saved-teacher", action="store_true", help="Reuse this run's training logits"
    )
    args = parser.parse_args()
    from .student import predict

    train, val, test = banking()
    RUN.mkdir(parents=True, exist_ok=True)
    if not args.saved_teacher:
        names, logits = teacher_logits(train)
        np.savez(RUN / "teacher.npz", names=names, logits=logits)
    with np.load(RUN / "teacher.npz") as archive:
        names, teacher = archive["names"], archive["logits"]
    labels = {s: i for i, s in enumerate(names)}
    y, yval, ytest = [
        np.array([labels[s] for _, s in rows]) for rows in (train, val, test)
    ]
    bins = 8192
    x, v, t = (matrix(rows, bins) for rows in (train, val, test))
    idf = (np.log((1 + len(y)) / (1 + x.getnnz(axis=0))) + 1).astype(np.float32)

    def normalize(mat):
        mat = mat.multiply(idf).tocsr()
        norm = np.maximum(np.sqrt(mat.multiply(mat).sum(1).A1), 1e-9)
        return mat.multiply((1 / norm)[:, None]).tocsr()

    x, v, t = map(normalize, (x, v, t))
    report = {
        "train": len(y),
        "validation": len(yval),
        "test": len(ytest),
        "bins": bins,
    }
    for name, mix in [("labels", 0.0), ("distilled", 0.5)]:
        nll, w = fit(x, v, y, yval, teacher, mix)
        scale = np.maximum(np.abs(w[:-1]).max(0) / 127, 1e-12)
        quant = np.rint(w[:-1] / scale).astype(np.int8)
        path = RUN / f"{name}.npz"
        np.savez(path, weights=quant, scale=scale, bias=w[-1], idf=idf, names=names)
        with np.load(path) as saved:
            model = dict(saved)
        correct = np.array([predict(model, s) == label for s, label in test])
        expected = (t @ (quant.astype(np.float32) * scale) + w[-1]).argmax(1)
        assert np.array_equal(expected == ytest, correct)
        report[name] = dict(
            validation_nll=nll,
            fp32_test_correct=int(((t @ w[:-1] + w[-1]).argmax(1) == ytest).sum()),
            int8_test_correct=int(correct.sum()),
            accuracy=float(correct.mean()),
            bytes=path.stat().st_size,
        )
        print(name, report[name], flush=True)
    (RUN / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
