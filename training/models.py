"""Reproducible candidate generation and fit loops for the Phase 3 benchmark."""
from copy import deepcopy
from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import SGDRegressor


ARMS = {"baseline": ["B0", "B1"], "linear": ["B2", "B2+T", "S", "T", "ST"],
        "hgb": ["S", "T", "ST"], "mlp": ["S", "T", "ST"]}
CAP = {"linear": 100, "hgb": 1000, "mlp": 200}
PATIENCE = {"linear": 10, "hgb": 30, "mlp": 15}
SEED = 42
TRIALS = 8
MIN_DELTA = 1e-4


def proposals(family, count=TRIALS, seed=SEED):
    rng = np.random.default_rng(seed)
    if family == "linear":
        return [{"alpha": 0.0, "eta0": 0.001}] + [
            {"alpha": 10.**rng.uniform(-6, 0), "eta0": 10.**rng.uniform(-4, -2)}
            for _ in range(count - 1)]
    if family == "hgb":
        space = list(product([7, 15, 31], [20, 100, 300], [0.03, 0.1]))
        ref = (15, 100, 0.1)
        space.remove(ref)
        values = [ref] + [space[i] for i in rng.permutation(len(space))[:count - 1]]
        return [dict(max_leaf_nodes=l, min_samples_leaf=n, learning_rate=r) for l, n, r in values]
    if family != "mlp":
        raise ValueError(family)
    result = [dict(depth=1, width=64, dropout=0., lr=.001, weight_decay=.0001, batch=1024)]
    for _ in range(count - 1):
        result.append(dict(depth=int(rng.integers(1, 5)), width=int(rng.choice([32, 64, 128, 256, 512])),
                           dropout=float(rng.uniform(0, .5)), lr=10.**rng.uniform(-5, -2),
                           weight_decay=float(rng.choice([0., 10.**rng.uniform(-6, -3)])),
                           batch=int(rng.choice([256, 1024]))))
    return result


def mae(y, predictions):
    result = np.abs(y - predictions).mean(dtype=np.float64)
    if not np.isfinite(result):
        raise ValueError("Nonfinite loss")
    return float(result)


class Selection:
    def __init__(self, patience):
        self.patience = patience
        self.reference = self.best = np.inf
        self.stale = 0
        self.history = []
        self.best_epoch = None

    def observe(self, stage, train, val):
        self.history.append({"stage": stage, "train_raw_mae": train, "validation_clipped_mae": val})
        if self.reference - val >= MIN_DELTA:
            self.reference, self.stale = val, 0
        else:
            self.stale += 1
        if val < self.best:
            self.best, self.best_epoch = val, stage
            return True
        return False

    def done(self):
        return self.stale >= self.patience


def fit_linear(xt, yt, xv, yv, p, seed, cap):
    model = SGDRegressor(loss="epsilon_insensitive", epsilon=0., penalty="l2", alpha=p["alpha"],
                         eta0=p["eta0"], learning_rate="invscaling", power_t=.25, fit_intercept=True,
                         early_stopping=False, shuffle=False, random_state=seed, tol=None)
    rng = np.random.default_rng(seed)
    tracker = Selection(PATIENCE["linear"])
    for epoch in range(1, cap + 1):
        perm = rng.permutation(len(yt))
        model.partial_fit(xt[perm], yt[perm])
        if tracker.observe(epoch, mae(yt, model.predict(xt)), mae(yv, model.predict(xv).clip(0, 1))):
            best_model = deepcopy(model)
        if tracker.done():
            break
    return best_model, tracker


class ValidationHGB(HistGradientBoostingRegressor):
    """Use sklearn's incremental raw predictions to score each tree against explicit Validation."""
    def _check_early_stopping_loss(self, raw_predictions, y_train, sample_weight_train,
                                   raw_predictions_val, y_val, sample_weight_val, n_threads=1):
        train = mae(y_train, raw_predictions.reshape(-1))
        val = mae(y_val, raw_predictions_val.reshape(-1).clip(0, 1))
        self.train_score_.append(-train)
        self.validation_score_.append(-val)
        # sklearn also invokes the hook before adding the first tree.
        if self.n_iter_:
            self.tracker.observe(self.n_iter_, train, val)
        return self.tracker.done()


def fit_hgb(xt, yt, xv, yv, p, seed, cap):
    model = ValidationHGB(loss="absolute_error", random_state=seed, max_iter=cap, early_stopping=True,
                          scoring="loss", n_iter_no_change=PATIENCE["hgb"], tol=MIN_DELTA, **p)
    model.tracker = Selection(PATIENCE["hgb"])
    model.fit(xt, yt, X_val=xv, y_val=yv)
    tracker = model.tracker
    model._predictors = model._predictors[:tracker.best_epoch]
    model.train_score_ = model.train_score_[:tracker.best_epoch + 1]
    model.validation_score_ = model.validation_score_[:tracker.best_epoch + 1]
    if not np.isclose(mae(yv, model.predict(xv).clip(0, 1)), tracker.best, atol=1e-9, rtol=0):
        raise RuntimeError("HGB checkpoint did not reproduce validation MAE")
    del model.tracker
    return model, tracker


class DenseNet:
    """CPU MLP using float32 matrix products and one linear output."""
    def __init__(self, dims, rng):
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(dims[:-1], dims[1:]):
            scale = (2. / n_in) ** .5 if n_out > 1 else (1. / n_in) ** .5
            self.weights.append((rng.standard_normal((n_in, n_out)) * scale).astype("float32"))
            self.biases.append(np.zeros(n_out, dtype="float32"))

    def forward(self, x, rng=None, dropout=0.):
        inputs, masks = [], []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            inputs.append(x)
            x = x @ w + b
            if i + 1 < len(self.weights):
                mask = (x > 0).astype("float32")
                if dropout and rng is not None:
                    mask *= (rng.random(x.shape, dtype=np.float32) >= dropout) / (1 - dropout)
                x *= mask
                masks.append(mask)
        return x.ravel(), inputs, masks

    def predict(self, x):
        return np.concatenate([self.forward(x[i:i + 4096])[0] for i in range(0, len(x), 4096)])


def fit_mlp(xt, yt, xv, yv, p, seed, cap):
    rng = np.random.default_rng(seed)
    model = DenseNet([xt.shape[1]] + [p["width"]] * p["depth"] + [1], rng)
    pars = model.weights + model.biases
    first = [np.zeros_like(v) for v in pars]
    second = [np.zeros_like(v) for v in pars]
    tracker = Selection(PATIENCE["mlp"])
    batch = p["batch"]
    step = 0
    for epoch in range(1, cap + 1):
        perm = rng.permutation(len(yt))
        for start in range(0, len(yt), batch):
            ids = perm[start:start + batch]
            preds, inputs, masks = model.forward(xt[ids], rng, p["dropout"])
            grad = (np.sign(preds - yt[ids]) / len(ids)).reshape(-1, 1)
            w_grad, b_grad = [], []
            for i in reversed(range(len(inputs))):
                w_grad.append(inputs[i].T @ grad)
                b_grad.append(grad.sum(axis=0))
                if i:
                    grad = (grad @ model.weights[i].T) * masks[i - 1]
            step += 1
            for j, (v, g) in enumerate(zip(pars, w_grad[::-1] + b_grad[::-1])):
                first[j] *= .9
                first[j] += .1 * g
                second[j] *= .999
                second[j] += .001 * g * g
                if j < len(model.weights):
                    v *= 1. - p["lr"] * p["weight_decay"]
                v -= p["lr"] * (first[j] / (1 - .9**step)) / (np.sqrt(second[j] / (1 - .999**step)) + 1e-8)
        train = mae(yt, model.predict(xt))
        val = mae(yv, model.predict(xv).clip(0, 1))
        if tracker.observe(epoch, train, val):
            best_model = deepcopy(model)
        if tracker.done():
            break
    return best_model, tracker


FITTER = {"linear": fit_linear, "hgb": fit_hgb, "mlp": fit_mlp}
