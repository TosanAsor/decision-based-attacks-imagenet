# SurFree vs HopSkipJump on ImageNet (ResNet-18)

Reproduction of a core experiment from **"SurFree: a fast surrogate-free black-box attack"** (Maho et al., CVPR 2021),
done for the AI and Cybersecurity course (paper P022), University of Luxembourg.
Author: Asor Louisa Tosan.

Task: compare the decision-based black-box attacks SurFree and HopSkipJump (HSJA) on one pretrained classifier,
using top-1 labels only, and report the median L2 distortion at 500, 1,000 and 5,000 queries.

## Setup used

- Model: torchvision ResNet-18 (ImageNet weights), inputs 224x224 in [0, 1], normalization inside the model.
- Data: 100 ImageNet-1k validation images that the model classifies correctly, streamed from Hugging Face
  (`ILSVRC/imagenet-1k`, shuffled with seed 0). 96 distinct classes.
- SurFree: the authors' code (https://github.com/t-maho/SurFree) with the settings of its `config_example.json`
  (DCT basis, `n_ortho=10`, `rho=0.98`, alpha line search), query budget 5,000.
- HopSkipJump: Foolbox 3 `HopSkipJumpAttack` with default settings, query budget 5,000.
- Query counting: both attacks only see the model through a wrapper (`QueryOracle` in `harness.py`) that counts every
  image sent to the model and keeps the smallest L2 distance among all queried images that were misclassified.
  The same rule is applied to both attacks. One run per image and attack, so the 500 / 1,000 / 5,000 values are
  read from the same 5,000-query run.
- Hardware: Google Colab, Tesla T4. The 100-image run took about 5,600 s (roughly 93 minutes).

## Results

Median L2 distortion over 100 images (lower is better). Raw per-image curves are in `results/surfree_results.json`.

| Queries | SurFree | HopSkipJump | HSJA / SurFree (95% bootstrap CI) | SurFree smaller on |
|---|---|---|---|---|
| 500 | 7.58 | 21.03 | 2.78 (2.03 to 3.04) | 100% of images |
| 1,000 | 5.16 | 12.15 | 2.35 (1.74 to 2.81) | 99% |
| 5,000 | 1.71 | 3.08 | 1.82 (1.58 to 2.19) | 97% |

![Median L2 vs queries](results/surfree_vs_hsja.png)

- SurFree has the lower median at every budget, and the gap narrows as the budget grows, as the paper reports.
- SurFree's median reaches HSJA's final 5,000-query median (3.08) after about 2,100 queries.
- Share of images below an L2 of 10 within 500 queries: SurFree 0.54, HSJA 0.22. The paper's Table 2 reports 0.44 and 0.13
  for the same quantity, so the ordering and rough size of the gap match, with both attacks doing somewhat better here.
- Success rate (an adversarial example found within 5,000 queries): SurFree 0.99, HSJA 1.00. On image 97 SurFree found
  no adversarial example, while HSJA did, starting from a large initial distortion (L2 about 120).
  A likely cause is SurFree's random-noise initialization, which I did not confirm.

## Limitations

- Different starting points: the paper starts all attacks from the same first adversarial example. Here SurFree uses
  the repository's noise initialization and HSJA uses Foolbox's own, so part of the early gap (median L2 at 50 queries:
  25 for SurFree, 45 for HSJA) comes from initialization and not from the attacks' search steps.
- Sample size and metric: the paper uses 350 images and reports means. This run uses 100 images and reports medians.
- Query counting is my own wrapper and not each library's internal counter.
- Attack randomness is not seeded, so run-to-run variation was not measured.
- One model (ResNet-18) and one dataset only.

## Reproduce

### Google Colab (recommended, needs a GPU)

1. Upload `notebooks/SurFree_vs_HSJA.ipynb` to https://colab.research.google.com and select Runtime > Change runtime type > T4 GPU.
2. ImageNet on Hugging Face is gated. Create a free account, accept the terms on the `ILSVRC/imagenet-1k` dataset page,
   and log in from the notebook when asked.
3. Run the cells in order. Run the 2-image smoke test (section 5) before the full run (section 6).
   Results are saved to Google Drive after every image, so an interrupted run resumes when you rerun the cells.

`results/colab_run_log.ipynb` is the executed notebook from the run reported above.

### Local machine

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
./setup_surfree.sh
hf auth login
python run_local.py --smoke
python run_local.py --n-images 100 --budget 5000 --out results.json
python analyze.py results.json
```

On CPU the full run is not practical (about 50 to 125 seconds per image at a 500-query budget, so many hours at 5,000).
If you change `--n-images` or `--seed`, delete the old output file first, because progress is keyed by image index.

## Files

- `harness.py`: query-counting wrapper, both attacks, image loading, summary table and plot.
- `run_local.py`: command-line runner for a local machine.
- `analyze.py`: bootstrap confidence intervals, win rates and threshold success rates from the saved results.
- `setup_surfree.sh`: downloads the authors' SurFree code (not redistributed here).
- `notebooks/SurFree_vs_HSJA.ipynb`: Colab notebook used for the experiment.
- `results/`: raw per-image results, summary table, plot and the executed Colab notebook.

## Credits and notes

- SurFree: Maho, Furon, Le Merrer, "SurFree: a fast surrogate-free black-box attack", CVPR 2021.
  Code by the authors: https://github.com/t-maho/SurFree.
- HopSkipJump (Chen, Jordan, Wainwright, 2020) through the Foolbox library.
- ImageNet images are not included in this repository and are subject to the ImageNet terms of access.
