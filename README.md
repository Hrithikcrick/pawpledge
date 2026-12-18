# PawPledge

A low-cost fundraising add-on for animal rescues, built for the Kaggle hackathon
[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good).

PawPledge turns each rescue pet's real care needs into a small, itemised funding goal, picks the
photo most likely to draw attention, and orders the donor feed so the pets expected to wait longest
are not drowned out by the most photogenic ones. Every model runs in the visitor's browser, so
inference costs nothing and uploaded photos never leave the device.

**Live demo:** https://hrithikcrick.github.io/pawpledge/  
**Notebook:** https://www.kaggle.com/code/hsiiestiitd27/pawpledge-ml-for-low-cost-rescue-fundraising

## What the ML does

| Model | Trained on | Used for | Runs |
|---|---|---|---|
| Care-need forecaster (LightGBM, 5 adoption-speed bands) | 14,993 Adoption Prediction listings | Days of care to fund, long-stay risk, sponsor eligibility, ranking | Browser (JSON trees) |
| Photo appeal coach (SigLIP 2 teacher distilled into PE-Core Small) | 9,912 Pawpularity photos + teacher labels on 18,510 adoption photos | Cover-photo choice, photo tips, ranking prior | Browser (ONNX Runtime Web) |
| Need-aware Thompson-sampling feed | Simulation on held-out forecasts | Donor feed order | Browser |

Validation details, ablations and error analysis are in the Kaggle notebook (`notebook/pawpledge.ipynb`).

## Repository layout

```
web/                 static site (deploy this folder as-is)
  index.html, css/, js/
  models/            vision.onnx (fp16-stored weights), forecaster.json
  data/              meta.json, catalog.json, demo photos
  vendor/ort/        onnxruntime-web 1.31.1 (MIT)
src/                 training, evaluation and export scripts
notebook/            Kaggle notebook (reproduces every number)
writeup/             Kaggle Writeup draft and cost model
```

## Run locally

```
cd web
python -m http.server 8000
```

Then open http://localhost:8000. A plain static server is enough; there is no build step.

## Deploy (free)

This repository deploys `web/` to GitHub Pages with the workflow in `.github/workflows/pages.yml`
(Settings → Pages → Source: GitHub Actions). Any static host works. GitHub Pages cannot set response
headers, so `web/coi-sw.js` adds the cross-origin isolation headers that multithreaded ONNX Runtime
needs; hosts that read `web/_headers` (Cloudflare Pages, Netlify) send them directly. Without isolation
the app still works, with single-threaded inference.

The demo pets in `web/data/` are a 48-listing subset of the competition's starter datasets, included
only to demonstrate the system; regenerate them with `src/build_web.py`.

Payments are simulated. A production deployment adds one serverless function that creates
checkout sessions on the shelter's own payment-gateway account (for example Stripe Connect,
or a Malaysian FPX gateway), so PawPledge never holds donor money.

## Rebuild the models

```
python src/prepare.py
python src/embed.py --list artifacts/img_core.csv --model PE-Core-T-16-384 --pretrained meta --out artifacts/emb/core_pe_t.npy
python src/embed.py --list artifacts/img_core.csv --model PE-Core-S-16-384 --pretrained meta --out artifacts/emb/core_pe_s.npy
python src/embed.py --list artifacts/img_core.csv --model vit_base_patch16_siglip_256.v2_webli --pretrained timm --out artifacts/emb/core_siglip2_b16.npy
python src/need_exp1.py
python src/appeal_exp.py --teacher siglip2_b16 --students pe_t pe_s
python src/need_final.py --teacher siglip2_b16 --student pe_s
python src/ranking_sim.py
python src/export.py --student pe_s --clip_name PE-Core-S-16-384
python src/build_web.py --student pe_s --clip_name PE-Core-S-16-384
python writeup/fill.py
```

The data comes from the competition's starter datasets (PetFinder.my Adoption Prediction and
Pawpularity), used under the competition's data terms. PawPledge never scrapes or queries the live
PetFinder.my site.

## Licence

Code: MIT. Documentation: CC BY 4.0. Model weights: SigLIP 2 and PE-Core are Apache 2.0.
PawPledge is an independent hackathon project and is not affiliated with PetFinder.my.
