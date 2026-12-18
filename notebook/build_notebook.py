"""Generate notebook/pawpledge.ipynb from the pipeline scripts in src/ plus analysis cells.

The notebook writes each module with %%writefile (so judges can read every line), runs the pipeline,
then plots validation and error analysis from the saved artifacts. Embeddings are cached: locally they
are reused; on Kaggle they are computed on the GPU.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# PawPledge: the ML behind a low-cost fundraising system for rescues

**PetFinder.my - AI Fur Good** hackathon notebook. It reproduces every number in the writeup and exports the two
models that the live web app runs **in the visitor's browser**:

| Model | Role in the product | Exported as |
|---|---|---|
| Care-need forecaster (LightGBM, 5 adoption-speed bands) | Sets each pet's funding goal (days of care x daily cost + missing vet items), long-stay risk for ranking and sponsor rules | `forecaster.json` (tree arrays, evaluated in JS) |
| Photo appeal coach (SigLIP 2 teacher distilled into PE-Core Small) | Picks the cover photo, gives evidence-backed photo tips, ranking prior; its embedding also feeds the forecaster | `vision.onnx` (ONNX Runtime Web) |
| Need-aware Thompson-sampling feed | Orders the donor feed | JS, tuned by the simulation in section 6 |

<!--SUMMARY-->

**Validation principles.** Rescuer-grouped CV for adoption data (a shelter never appears in train and test),
early stopping on an inner split of the training fold only, text transforms fit inside folds, teacher pseudo-labels
for distillation produced by a teacher that never saw the evaluation fold, and every model compared with a naive baseline.
""")

md("## 0. Setup")
code("""
import os, sys, subprocess, pathlib
ON_KAGGLE = pathlib.Path('/kaggle/input').exists()
if ON_KAGGLE:
    # PE-Core needs a recent open_clip and SigLIP 2 a recent timm (versions used locally: open_clip 4.3, timm 1.0.32)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'open_clip_torch>=4.0', 'timm>=1.0.20', 'onnx', 'onnxruntime'], check=False)
    os.chdir('/kaggle/working')
else:
    os.chdir(pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebook' else pathlib.Path.cwd())
os.makedirs('src', exist_ok=True); os.makedirs('artifacts/emb', exist_ok=True)
print('working dir:', os.getcwd(), '| Kaggle:', ON_KAGGLE)
""")

md("""
## 1. Pipeline modules
Each cell below writes one module to `src/`. They are the exact files used to build the web app
(github repo `src/`). `common.py` holds the deployable feature definition that the browser re-implements.
""")
for f in ["common.py", "need_lib.py", "appeal_lib.py", "image_feats.py", "embed.py", "prepare.py", "need_exp1.py",
          "appeal_exp.py", "need_final.py", "ranking_sim.py", "export.py", "web_cfg.json"]:
    code(f"%%writefile src/{f}\n" + (SRC / f).read_text(encoding="utf-8"))

md("""
## 2. Image embeddings
Teacher: **SigLIP 2 ViT-B/16 @256** (Apache 2.0). Students: **PE-Core Tiny** and **PE-Core Small** @384 (Apache 2.0),
small enough to run in a browser; Small is shipped. Set `BIG_TEACHER = True` on a Kaggle GPU to use SigLIP 2 SO400M @378 instead.
""")
code("""
BIG_TEACHER = False
TEACHER = ('vit_so400m_patch14_siglip_378.v2_webli', 'siglip2_so400m') if BIG_TEACHER else ('vit_base_patch16_siglip_256.v2_webli', 'siglip2_b16')
!python src/prepare.py
def run_embed(model, pretrained, tag, bs=32):
    out = f'artifacts/emb/core_{tag}.npy'
    if os.path.exists(out):
        print('cached', out); return
    subprocess.run([sys.executable, 'src/embed.py', '--list', 'artifacts/img_core.csv', '--model', model,
                    '--pretrained', pretrained, '--out', out, '--bs', str(bs), '--workers', '4' if ON_KAGGLE else '0'], check=True)
run_embed(TEACHER[0], 'timm', TEACHER[1])
run_embed('PE-Core-T-16-384', 'meta', 'pe_t')
run_embed('PE-Core-S-16-384', 'meta', 'pe_s')
""")

md("## 3. Photo appeal: baselines, teacher, students, distillation")
code("""
!python src/appeal_exp.py --teacher {TEACHER[1]} --students pe_t pe_s
""")
code("""
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
tab = pd.read_csv('artifacts/appeal_exp.csv', index_col=0)
ax = tab['rmse'].sort_values().plot.barh(figsize=(8, 4), color='#0f6b62')
ax.set_xlim(17, 21); ax.set_xlabel('5-fold CV RMSE on Pawpularity (lower is better)'); ax.set_title('Photo appeal models')
for i, v in enumerate(tab['rmse'].sort_values()): ax.text(v + 0.03, i, f'{v:.2f}', va='center')
plt.tight_layout(); plt.show()
""")
md("""
**Error analysis.** Regression to the mean: the model compresses predictions toward ~38, so it under-rates
the rare viral photos (Pawpularity 100 is a ceiling bucket). In the product we therefore use appeal *relatively*
(which of a shelter's own photos is strongest), never as an absolute promise.
""")
code("""
o = np.load('artifacts/appeal_oofs.npz'); y = o['y']; best = 'pe_s_distilled'
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bins = pd.cut(y, [0, 20, 30, 40, 50, 60, 80, 100])
df = pd.DataFrame(dict(y=y, teacher=o['teacher_blend'], student=o[best], bin=bins))
g = df.groupby('bin', observed=True)[['y', 'teacher', 'student']].mean()
g.plot(ax=ax[0], marker='o'); ax[0].set_title('Mean prediction by true Pawpularity bin'); ax[0].set_ylabel('score')
res = df.student - df.y
ax[1].hist(res, bins=50, color='#e8673c'); ax[1].set_title('Student residuals (pred - true)')
plt.tight_layout(); plt.show()
ex = json.load(open('artifacts/appeal_extra.json'))
print('Pairwise accuracy (pairs with true gap >= 10):', {k: round(v, 3) for k, v in ex['pairwise'].items()})
""")
md("""
**Which photo tips are real?** The 12 hand-labelled composition flags are predictable from the embedding
(AUC 0.83-0.99) but almost none of them move Pawpularity. Only **Blur** clears p < 0.05 with an effect over 1 point,
so the app shows a blur tip and nothing else; everything else comes from the learned appeal score.
""")
code("""
fe = pd.read_csv('artifacts/appeal_flag_effects.csv').sort_values('effect')
ax = fe.plot.barh(x='flag', y='effect', legend=False, figsize=(7, 4), color=np.where(fe.p_value < 0.05, '#e8673c', '#c9c2b8'))
ax.axvline(0, color='k', lw=.8); ax.set_xlabel('Mean Pawpularity difference (flag present - absent)'); ax.set_title('Composition flags: orange = p < 0.05')
plt.tight_layout(); plt.show(); fe.round(4)
""")

md("""
## 4. Care-need forecaster
Target: AdoptionSpeed (0 same day, 1: 1-7 days, 2: 8-30, 3: 31-90, 4: not adopted within 100 days).
**Rescuer-grouped** StratifiedGroupKFold(5). The original 2019 leaderboard used random splits, where one
rescuer's near-identical listings leak across folds, so our numbers are lower but honest.
""")
code("""
!python src/need_exp1.py
!python src/need_final.py --teacher {TEACHER[1]} --student pe_s
""")
code("""
abl = pd.read_csv('artifacts/need_ablation.csv', index_col=0)
display(abl[['qwk', 'auc_long', 'auc_100', 'logloss', 'mae_days']].round(3))
s = json.load(open('artifacts/need_summary.json'))
rel = pd.DataFrame(s['reliability'])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([0, 1], [0, 1], 'k--', lw=.8); ax[0].plot(rel.pred, rel.obs, 'o-', color='#0f6b62')
ax[0].set_title(f"Reliability of P(wait > 30 days), ECE = {s['need']['ece_long']:.3f}"); ax[0].set_xlabel('predicted'); ax[0].set_ylabel('observed')
cm = np.array(s['confusion']); im = ax[1].imshow(cm / cm.sum(1, keepdims=True), cmap='Greens')
ax[1].set_title('Confusion (row-normalised, argmax)'); ax[1].set_xlabel('predicted band'); ax[1].set_ylabel('true band')
for i in range(5):
    for j in range(5): ax[1].text(j, i, cm[i, j], ha='center', va='center', fontsize=8)
plt.tight_layout(); plt.show()
display(pd.read_csv('artifacts/need_segments.csv', index_col=0).round(3))
print('Top features (gain share):', s['need']['importance'][:8])
print('Mean funded days if band 4 = 100/120/180 days:', s['need']['class4_sensitivity'])
""")
md("""
**Reading the results.**
* The in-browser photo features (student appeal + 16-d embedding PCA) are the single biggest gain over the
  tabular model, larger than paid text APIs (Google NL sentiment, TF-IDF), which actually *hurt* under grouped CV.
  The deployed model is therefore also the cheapest one.
* Calibration is what matters for budgeting: P(long stay) is well calibrated, so a goal built on the
  expected stay is unbiased on average even though single pets can be off by about a month (days MAE).
* The middle bands (1-7 vs 8-30 vs 31-90 days) are the hardest to separate; the model is best at the extremes,
  which are exactly the pets the feed and sponsors act on (likely 100+ day stays).
""")

md("## 5. Does photo appeal relate to real adoption outcomes?")
code("""
from scipy import stats
sys.path.insert(0, 'src'); from common import ADOPT
X = pd.read_parquet('artifacts/deploy_X.parquet'); tr = pd.read_csv(ADOPT / 'train' / 'train.csv')
has = tr.PhotoAmt.values > 0
rho = stats.spearmanr(X.appeal.values[has], tr.AdoptionSpeed.values[has])
ax = pd.DataFrame(dict(appeal=X.appeal.values[has], speed=tr.AdoptionSpeed.values[has])).boxplot(column='appeal', by='speed', figsize=(7, 4), showfliers=False)
ax.set_title(f'Student appeal of first photo by adoption-speed band (Spearman {rho.correlation:.3f}, p={rho.pvalue:.1e})'); plt.suptitle(''); plt.show()
""")
md("""
The appeal model was trained only on Pawpularity page views, yet photos it rates higher belong to pets adopted
faster in a *different* dataset. That is our evidence that choosing the strongest cover photo is worth doing.
""")

md("""
## 6. Feed ranking simulation
Real listings with their **out-of-fold** forecast and photo appeal; synthetic donors whose true pull is only
partly captured by predicted appeal (correlation 0.47, matching the appeal model's CV R^2 of about 0.22).
Donors see 8 cards with position bias; funded pets leave the feed. 5 repetitions x 300 pets x 15,000 sessions.
""")
code("""
!python src/ranking_sim.py
""")
code("""
R = pd.read_csv('artifacts/ranking_sim_runs.csv')
main = R[(R.appeal_r == 0.47) & (R.urgency == 0.0)].groupby('policy', sort=False)[['funds', 'long_share', 'pct_long_funded', 'gini']].mean()
display(main.round(3))
ax = main.plot.scatter(x='funds', y='long_share', figsize=(7, 4), s=60, color='#0f6b62')
for k, r in main.iterrows(): ax.annotate(k.replace('PawPledge: ', ''), (r.funds, r.long_share), fontsize=8, xytext=(4, 2), textcoords='offset points')
ax.set_xlabel('total funds raised (RM, simulated)'); ax.set_ylabel('share of funds to pets that really waited 30+ days')
plt.tight_layout(); plt.show()
""")
md("""
**Honest caveats.** The donors are synthetic, so only the *direction and size* of trade-offs are informative.
With an "oracle" appeal signal (r = 1, also in `ranking_sim_runs.csv`) sorting by appeal raises the most money;
with a realistic, noisy signal, learning conversion online (Thompson sampling) wins, and the need term moves
money toward long-stayers for under 1% of total funds. The finish-what-is-started bonus is what keeps many
campaigns completing instead of everyone being part-funded (compare the 'no finish bonus' ablation).
The extra boost for low-appeal photos had no measurable effect (compare 'no fairness boost'); we report it as a null result.
""")

md("## 7. Export for the browser and parity checks")
code("""
!python src/export.py --student pe_s --clip_name PE-Core-S-16-384
ex = json.load(open('artifacts/export_summary.json'))['parity']; ex
""")
md("""
Dynamic int8 quantisation broke the ViT (rank agreement with fp32 only 0.3-0.7), so we ship **fp16-stored weights
with fp32 compute** (Cast nodes folded at load): half the download, max deviation 0.05 appeal points.
The LightGBM trees evaluated from JSON match LightGBM exactly. In the browser we measured a mean absolute
difference of about 2 appeal points versus Python on the original photos, mostly from JPEG re-compression and canvas
resizing; harmless for choosing among one shelter's own photos.
""")

md("## 8. Results at a glance")
code("""
need = json.load(open('artifacts/need_summary.json'))['need']; ap = pd.read_csv('artifacts/appeal_exp.csv', index_col=0)['rmse']
rows = [('Forecaster QWK (grouped CV)', need['qwk']), ('Forecaster AUC, wait > 30 days', need['auc_long']),
        ('Care-days MAE vs constant baseline', f"{need['mae_days']:.1f} vs {need['baseline_mae_days']:.1f}"),
        ('P(long) calibration error (ECE)', need['ece_long']),
        ('Appeal RMSE: mean baseline', ap['baseline: predict mean'])] + [(k, v) for k, v in ap.items() if k.startswith(('teacher', 'student'))]
pd.DataFrame(rows, columns=['metric', 'value'])
""")
def headline():
    """Key results from the saved artifacts, inserted into the intro cell (blank if the pipeline has not run)."""
    import json
    import pandas as pd
    A = ROOT / "artifacts"
    try:
        need = json.load(open(A / "need_summary.json"))["need"]
        abl = pd.read_csv(A / "need_ablation.csv", index_col=0)
        ap = pd.read_csv(A / "appeal_exp.csv", index_col=0)["rmse"]
        R = pd.read_csv(A / "ranking_sim_runs.csv")
    except FileNotFoundError:
        return ""
    m = R[(R.appeal_r == 0.47) & (R.urgency == 0.0)].groupby("policy").mean(numeric_only=True)
    ours, srt = m.loc["PawPledge: need-aware TS (lambda 1)"], m.loc["Sort by photo appeal"]
    tab = abl.loc[[i for i in abl.index if i.startswith("M3")][0]]
    stu = [k for k in ap.index if k.startswith("student pe_s") and "distillation" in k][0]
    tea = [k for k in ap.index if k.startswith("teacher") and "blend" in k][0]
    return (
        "**Key results** (all from this notebook):\n"
        f"* Forecaster, rescuer-grouped CV: QWK {need['qwk']:.3f} (tabular only {tab.qwk:.3f}), "
        f"AUC for a 30+ day wait {need['auc_long']:.3f}, ECE {need['ece_long']:.3f}, care-days MAE {need['mae_days']:.1f} vs {need['baseline_mae_days']:.1f} for a constant.\n"
        f"* Photo appeal RMSE: mean baseline {ap['baseline: predict mean']:.2f}, SigLIP 2 teacher {ap[tea]:.2f}, in-browser PE-Core Small {ap[stu]:.2f}; "
        f"higher appeal goes with faster adoption (Spearman {need['spearman_appeal_speed']:.2f} with the adoption-speed band).\n"
        f"* Simulated feed: {ours.funds / srt.funds - 1:+.0%} funds vs sorting by appeal, "
        f"{ours.long_share:.0%} of funds to pets that waited 30+ days (appeal-sorted {srt.long_share:.0%}).\n"
    )


C[0]["source"] = C[0]["source"].replace("<!--SUMMARY-->", headline())
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, str(ROOT / "notebook" / "pawpledge.ipynb"))
print("wrote notebook with", len(C), "cells")
