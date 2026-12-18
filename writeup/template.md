# PawPledge: itemised, need-aware fundraising that runs for almost nothing

**Live demo:** https://hrithikcrick.github.io/pawpledge/ · **Notebook:** https://www.kaggle.com/code/hsiiestiitd27/pawpledge-ml-for-low-cost-rescue-fundraising · **Code (MIT):** https://github.com/Hrithikcrick/pawpledge · **Video:** [VIDEO_URL]

## The problem

A rescue's costs scale with how long each animal waits: every extra week is food, cleaning and vet care. Yet the usual "Donate" button asks for money with no amount, no reason and no end point. Meanwhile, the pets who wait longest, often adults with ordinary photos, get the fewest views, so they also attract the least money.

PawPledge is an add-on for PetFinder.my listings, also usable as a standalone page, that fixes three things:

1. **An honest, itemised goal for every pet.** "RM {ex_goal} covers {ex_days} days of food and shelter care plus the vet items this dog still needs" beats an open-ended appeal.
2. **The right pets in front of donors.** The feed promotes pets likely to wait longest, without burying them under the most photogenic ones.
3. **A reason for sponsors to pay.** Brands and clinics fund matching pools with rules such as "double gifts to pets likely to wait 30+ days".

## Who pays and how money moves

* **Donors** give once (sized to items: "RM {ex_gift} = one week of care") or become **monthly guardians** of a long-stay pet.
* **Sponsors** (pet-food brands, clinics, employers) pre-fund **matching pools**. In a 50,000-person field experiment, announcing a 1:1 match raised the share of people who gave by about 22%, and larger ratios added nothing (Karlan & List, 2007), so 1:1 is the default. Sponsors get placement on campaign pages and an impact report.
* **Money never touches PawPledge.** Production checkout creates a session on the shelter's own payment-gateway account (for example Stripe Connect or a Malaysian FPX gateway). The demo simulates this step and labels it **sandbox** everywhere; the ledger, sponsor matching and receipts are fully implemented client-side.
* When a pet is adopted early, its leftover funds roll to the next pet at the same shelter.

## The models (all validated in the notebook)

**1. Care-need forecaster.** LightGBM predicts the five AdoptionSpeed bands from 14,993 PetFinder.my listings. The expected wait sets the days of care a campaign asks for (capped at 90). P(wait > 30 days) drives the feed and sponsor rules. Validation uses **rescuer-grouped 5-fold CV**, so a shelter never appears in both train and test. That is stricter than the 2019 leaderboard's random splits, and it matches how a new shelter will experience the model.

| Model (grouped CV) | QWK | AUC wait > 30 d | Care-days MAE |
|---|---|---|---|
| Class prior | 0.000 | 0.500 | {b0_mae:.1f} |
| Logistic regression | {b1_qwk:.3f} | {b1_auc:.3f} | {b1_mae:.1f} |
| LightGBM tabular + rescuer + text stats | {m3_qwk:.3f} | {m3_auc:.3f} | {m3_mae:.1f} |
| + paid APIs (TF-IDF, Google NL sentiment) | {m4_qwk:.3f} | {m4_auc:.3f} | {m4_mae:.1f} |
| **Deployed: + in-browser photo features** | **{m5_qwk:.3f}** | **{m5_auc:.3f}** | **{m5_mae:.1f}** |

The cheapest model is also the best one. Paid text APIs *hurt* under grouped CV, while the browser's photo embedding helps most. P(long stay) is well calibrated (ECE {ece:.3f}), which is what matters for budgeting. Error analysis shows the model is strongest at the extremes (same week vs 100+ days) and weakest between 8-30 and 31-90 days. Accuracy is similar for dogs and cats and for small and large rescuers.

**2. Photo appeal coach.** A **SigLIP 2** teacher learns Pawpularity (page-view-based appeal) from 9,912 photos. It is distilled into **PE-Core Small**, small enough for the browser, using teacher pseudo-labels on {n_unl:,} unlabelled adoption photos. CV RMSE: mean baseline {base_rmse:.2f}, hand-labelled composition flags {flags_rmse:.2f}, teacher {teacher_rmse:.2f}, in-browser student {student_rmse:.2f}. The student orders a pair of photos correctly {pair:.0%} of the time.

Two findings shaped the product. First, the 12 composition flags ("eyes visible", "close-up" and so on) are easy to detect but barely move appeal. Only blur matters ({blur:+.1f} points), so the app gives a blur tip and nothing else, instead of generic photo advice. Second, appeal transfers to real outcomes: photos the model rates higher belong to pets **adopted faster** in the separate adoption dataset (Spearman {rho:.2f}, p ≈ {rho_p:.0e}). That justifies auto-picking the cover photo.

**3. Need-aware feed.** Thompson sampling learns each campaign's click-to-give rate. Its prior comes from photo appeal, weighted by long-stay risk, a boost for low-appeal photos and a "finish what's started" bonus. In a simulation on real held-out forecasts with synthetic donors (appeal only partly predicts true pull, r = 0.47), it raised **{sim_funds_vs_appeal:.0%} more** than sorting by appeal and sent **{sim_long:.0%}** of funds to pets that really waited 30+ days (appeal-sorted: {sim_long_appeal:.0%}). Against plain Thompson sampling it gives up {sim_cost_vs_ts:.1%} of total funds for that shift. The ablation shows the finish bonus is essential: without it, money spreads too thin and only {nofin_long_funded:.0%} of long-stay pets reach their goal instead of {ours_long_funded:.0%}. The low-appeal boost made no measurable difference ({nofair_long:.1%} vs {sim_long:.1%} of funds to long-stay pets); it is kept only as a cheap, visible nudge. The donors are synthetic, so only the direction of these effects carries over.

## Safeguards

A hidden bot-trap field, per-browser velocity limits (more than 5 checkouts a minute triggers a human check; Cloudflare Turnstile in production), and a card-testing rule (three payments under RM 2 in 10 minutes are blocked and flagged). Server-side rate limits and gateway fraud screening apply in production. Shelters must be verified and post receipts for vet items. Goal items are tied to visible health fields, so inflating a goal is auditable. Because no money is held, there is no balance to steal.

## Cost per 1,000 active users (monthly)

All ML runs on users' devices: ONNX Runtime Web for the photo model ({model_mb} MB, fetched only by shelters and cached), and a {forecaster_mb} MB JSON forest. The site is static files plus one serverless endpoint.

| | Per 1,000 users |
|---|---|
| Static hosting and bandwidth (~{gb:.1f} GB, inside free tiers) | RM 0 |
| Serverless API ({calls:,} calls) and a fixed USD 5 plan | ≈ RM {hosting_rm:.0f} |
| Inference | RM 0 |
| **Expected funds raised** (1.5% give RM 30; 10% go monthly; sponsors add 25%) | **≈ RM {gross:.0f}** |
| Gateway fees (3%) | ≈ RM {fees:.0f} |

Running cost is about {cost_share:.1%} of funds raised, and the fixed USD 5 shrinks per user as traffic grows. The binding constraint is donor traffic, not compute. Every assumption is editable on the Impact & costs page.

## Limitations

The adoption data is from around 2018-2019 and needs a refresh. AdoptionSpeed bands are coarse, so a single goal can be off by about a month. Pawpularity measures views, not gifts, so real conversion must be learned online. The ranking results come from simulation. Item prices are illustrative defaults for shelters to edit. The forecaster mirrors past adopter preferences; PawPledge uses that signal to send *more* money to overlooked pets, never to hide them.
