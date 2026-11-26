"""SurFree vs HopSkipJump (HSJA) reproduction harness.

Fair comparison idea: both attacks only see the model through QueryOracle, which
counts every image sent to the model and tracks the smallest L2 distortion among
all queried images that were misclassified (top-1 label only). We read the
best-distortion-so-far at 500 / 1000 / 5000 queries from that log, so the two
attacks are measured by exactly the same rule.
"""
import contextlib
import io
import json
import os
import time

import numpy as np
import torch
import torchvision
from torchvision import transforms as T

CHECKPOINTS = list(range(50, 5001, 50))  # includes 500, 1000, 5000
REPORT_AT = [500, 1000, 5000]


class BudgetExceeded(Exception):
    pass


class QueryOracle(torch.nn.Module):
    """Wraps a classifier. Counts queries and logs best L2 of any adversarial queried."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.reset(None, None, 0)

    def reset(self, x0, y0, budget):
        self.x0 = x0
        self.y0 = None if y0 is None else int(y0)
        self.budget = int(budget)
        self.queries = 0
        self.best = float("inf")
        self.at = {c: float("inf") for c in CHECKPOINTS}

    def forward(self, x):
        logits = self.model(x)
        if self.x0 is not None:
            with torch.no_grad():
                self._account(x, logits)
        return logits

    def _account(self, x, logits):
        # Skip all-zero placeholder inputs (SurFree pads batches with zeros; not real queries).
        real = x.flatten(1).abs().sum(1) > 0
        xs, preds = x[real], logits[real].argmax(1)
        m = len(xs)
        if m == 0:
            return
        m_eff = max(0, min(m, self.budget - self.queries))
        if m_eff > 0:
            xs, preds = xs[:m_eff], preds[:m_eff]
            d = (xs - self.x0).flatten(1).norm(dim=1)
            d = torch.where(preds != self.y0, d, torch.full_like(d, float("inf")))
            run = torch.cummin(d, dim=0).values
            run = torch.minimum(run, torch.tensor(self.best, device=run.device, dtype=run.dtype))
            lo, hi = self.queries, self.queries + m_eff
            for c in CHECKPOINTS:
                if lo < c <= hi:
                    self.at[c] = float(run[c - lo - 1])
            self.best = float(run[-1])
            self.queries = hi
        # carry best forward to checkpoints already passed but not hit exactly
        if m_eff < m or self.queries >= self.budget:
            for c in CHECKPOINTS:
                if c > self.queries and c <= self.budget and self.at[c] == float("inf"):
                    self.at[c] = self.best
            raise BudgetExceeded()

    def curve(self):
        # Make the curve monotone and fill gaps between checkpoint hits.
        out, best = [], float("inf")
        for c in CHECKPOINTS:
            v = self.at[c]
            best = min(best, v)
            out.append(best)
        return out


def get_model(device):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    net = torchvision.models.resnet18(weights=weights).eval()
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    model = torch.nn.Sequential(torchvision.transforms.Normalize(mean=mean, std=std), net).eval()
    return model.to(device)


PREPROCESS = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])


def load_imagenet_val(n, model, device, seed=0, hf_token=None, shuffle_buffer=2000):
    """Stream ImageNet-1k validation from Hugging Face; keep first n images the model gets right."""
    from datasets import load_dataset

    kwargs = dict(split="validation", streaming=True)
    if hf_token:
        kwargs["token"] = hf_token
    try:
        ds = load_dataset("ILSVRC/imagenet-1k", **kwargs)
    except Exception as e:  # older datasets versions need trust_remote_code
        print("Retrying with trust_remote_code=True:", repr(e)[:120])
        ds = load_dataset("ILSVRC/imagenet-1k", trust_remote_code=True, **kwargs)
    ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    xs, ys = [], []
    for ex in ds:
        img = ex["image"].convert("RGB")
        x = PREPROCESS(img).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(model(x).argmax(1))
        if pred == int(ex["label"]):
            xs.append(x)
            ys.append(int(ex["label"]))
        if len(xs) >= n:
            break
    return xs, ys


def load_repo_images(folder, model, device):
    """Fallback: the 5 images shipped with the SurFree repo. No labels, so we attack the predicted class."""
    xs, ys = [], []
    from PIL import Image

    for f in sorted(os.listdir(folder)):
        img = Image.open(os.path.join(folder, f)).convert("RGB")
        x = PREPROCESS(img).unsqueeze(0).to(device)
        with torch.no_grad():
            ys.append(int(model(x).argmax(1)))
        xs.append(x)
    return xs, ys


SURFREE_RUN = {
    "basis_params": {
        "basis_type": "dct",
        "dct_type": "full",
        "function": "constant",
        "frequence_range": [0, 0.5],
    }
}


def surfree_init(budget):
    # Mirrors config_example.json from the SurFree repo, with the budget raised.
    return dict(
        steps=100000,
        max_queries=budget,
        BS_gamma=0.01,
        BS_max_iteration=10,
        rho=0.98,
        T=1,
        theta_max=30,
        n_ortho=10,
        with_distance_line_search=False,
        with_interpolation=False,
        with_alpha_line_search=True,
        quantification=False,
    )


def attack_surfree(oracle, x, y, budget):
    from surfree import SurFree

    oracle.reset(x, y, budget)
    attack = SurFree(**surfree_init(budget))
    labels = torch.tensor([y], device=x.device)
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # SurFree prints every step
            attack(oracle, x, labels, **SURFREE_RUN)
    except BudgetExceeded:
        pass
    return oracle.curve()


def attack_hsja(oracle, fmodel, x, y, budget):
    import foolbox as fb

    oracle.reset(x, y, budget)
    attack = fb.attacks.HopSkipJumpAttack(steps=1000)  # budget stops it, not steps
    criterion = fb.criteria.Misclassification(torch.tensor([y], device=x.device))
    try:
        attack(fmodel, x, criterion, epsilons=None)
    except BudgetExceeded:
        pass
    return oracle.curve()


def run_experiment(xs, ys, model, device, budget=5000, out_path="results.json", log_every=1):
    import foolbox as fb

    oracle = QueryOracle(model).eval()
    fmodel = fb.PyTorchModel(oracle, bounds=(0, 1), device=device)

    results = {}
    if os.path.exists(out_path):  # resume after a Colab disconnect
        results = json.load(open(out_path))
        print(f"Resuming: {len(results)} images already done")

    t0 = time.time()
    for i, (x, y) in enumerate(zip(xs, ys)):
        if str(i) in results:
            continue
        s = attack_surfree(oracle, x, y, budget)
        h = attack_hsja(oracle, fmodel, x, y, budget)
        results[str(i)] = {
            "label": y,
            "surfree": [None if np.isinf(v) else v for v in s],
            "hsja": [None if np.isinf(v) else v for v in h],
        }
        json.dump(results, open(out_path, "w"))
        if (i + 1) % log_every == 0:
            print(f"image {i + 1}/{len(xs)} done, {time.time() - t0:.0f}s elapsed")
    return results


def _col(results, attack, c):
    j = CHECKPOINTS.index(c)
    return np.array([np.inf if r[attack][j] is None else r[attack][j] for r in results.values()])


def summarize(results):
    import pandas as pd

    rows = []
    for c in REPORT_AT:
        for name, key in [("SurFree", "surfree"), ("HopSkipJump", "hsja")]:
            v = _col(results, key, c)
            ok = np.isfinite(v)
            rows.append(
                {
                    "queries": c,
                    "attack": name,
                    "median L2": float(np.median(v)) if ok.mean() > 0.5 else float("inf"),
                    "mean L2 (found)": float(v[ok].mean()) if ok.any() else float("nan"),
                    "success rate": float(ok.mean()),
                    "n images": len(v),
                }
            )
    return pd.DataFrame(rows)


def plot(results, path="surfree_vs_hsja.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, key, style in [("SurFree", "surfree", "-"), ("HopSkipJump", "hsja", "--")]:
        med = []
        for c in CHECKPOINTS:
            v = _col(results, key, c)
            med.append(np.median(v) if np.isfinite(v).mean() > 0.5 else np.nan)
        ax.plot(CHECKPOINTS, med, style, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of queries")
    ax.set_ylabel("Median L2 distortion")
    ax.set_title("ResNet-18 / ImageNet: median L2 vs queries")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return path
