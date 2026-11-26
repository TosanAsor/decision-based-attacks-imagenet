"""Run the SurFree vs HopSkipJump comparison on your own machine.

Examples:
  python run_local.py --smoke
  python run_local.py --n-images 100 --budget 5000 --out results.json
  python run_local.py --source repo --smoke     (images shipped with the SurFree repo, no Hugging Face needed)

A GPU is strongly recommended for the full run. Results are saved after every
image and the run resumes from the saved file. Delete the output file if you
change --n-images or --seed, because progress is keyed by image index.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "surfree_src"))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import harness  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n-images", type=int, default=100)
p.add_argument("--budget", type=int, default=5000)
p.add_argument("--out", default="results.json")
p.add_argument("--source", choices=["hf", "repo"], default="hf")
p.add_argument("--smoke", action="store_true", help="2 images, 500 queries, to check everything works")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
model = harness.get_model(device)

if a.smoke:
    a.n_images, a.budget, a.out = 2, 500, "smoke.json"
    if os.path.exists(a.out):
        os.remove(a.out)

if a.source == "hf":
    xs, ys = harness.load_imagenet_val(a.n_images, model, device, seed=a.seed)
else:
    xs, ys = harness.load_repo_images(os.path.join(HERE, "SurFree", "images"), model, device)
    xs, ys = xs[: a.n_images], ys[: a.n_images]
print(len(xs), "images loaded")

results = harness.run_experiment(xs, ys, model, device, budget=a.budget, out_path=a.out, log_every=1)

if a.smoke:
    j = harness.CHECKPOINTS.index(500)
    for k, r in results.items():
        print("image", k, "| SurFree L2 @500:", r["surfree"][j], "| HSJA L2 @500:", r["hsja"][j])
else:
    df = harness.summarize(results)
    print(df.round(3).to_string(index=False))
    df.to_csv("surfree_vs_hsja_table.csv", index=False)
    print("Saved plot:", harness.plot(results))
