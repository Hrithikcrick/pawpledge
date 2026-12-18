"""Offline simulation of feed-ranking policies with synthetic donors.

Pets are real Adoption Prediction listings with their *out-of-fold* forecast (p_long) and photo appeal,
and their true AdoptionSpeed. Donors see the top K cards with position bias and give with a probability
driven by photo appeal (and, in a sensitivity run, by urgency). Funded pets leave the feed.
"""
import json

import numpy as np
import pandas as pd

from common import ART, CLASS_DAYS
from need_lib import load_adoption

CFG = json.load(open(ART.parent / "src" / "web_cfg.json"))
C = CFG["costs"]


def goals(df, probs):
    exp = probs @ CLASS_DAYS
    days = np.clip(np.round(exp), 7, C["cap_days"])
    food = np.where(df.Type == 2, C["food_per_day"]["cat"],
                    df.MaturitySize.astype(str).map(C["food_per_day"]["dog"]).fillna(5.0).astype(float))
    q = df.Quantity.clip(lower=1).values
    g = (food + C["overhead_per_day"]) * days * q
    sp = np.where(df.Type == 2, "cat", "dog")
    g += np.where(df.Health == 3, C["serious_injury"], np.where(df.Health == 2, C["minor_injury"], 0)) * q
    g += np.where(df.Vaccinated == 2, [C["vaccination"][s] for s in sp], 0) * q
    g += np.where(df.Dewormed == 2, C["deworming"], 0) * q
    ster = [C["sterilization"][s]["m" if gd == 1 else "f"] for s, gd in zip(sp, df.Gender)]
    g += np.where((df.Sterilized == 2) & (df.Age >= 4), ster, 0) * q
    return np.ceil(g / 10) * 10


def gini(x):
    x = np.sort(x)
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else 0.0


def need_weight(p_long, appeal, frac, fair=0.6, finish=1.0):
    """Long-stay risk x exposure boost for low-appeal photos x 'finish what is started' bonus.
    Mirrors needWeight() in web/js/ranking.js."""
    return (0.25 + p_long) * (1 + fair * (0.4 - appeal)) * (1 + finish * frac)


def simulate(pol, P, sessions=15000, K=8, base=0.03, urgency=0.0, seed=0, lam=1.0, fair=0.6, strength=20, finish=1.0,
             r=0.47):
    """r = correlation between predicted appeal and a pet's true pull on donors. The appeal model's CV
    R^2 is about 0.22 (r ~ 0.47), so predicted appeal is a noisy signal; r=1 is an 'oracle' sensitivity run."""
    rng = np.random.RandomState(seed)
    n = len(P)
    raised = np.zeros(n)
    views = np.zeros(n); gifts = np.zeros(n)
    appeal = P.appeal.values / 100
    z = (appeal - appeal.mean()) / appeal.std()
    latent = r * z + np.sqrt(1 - r ** 2) * np.random.RandomState(1000 + seed).randn(n)
    true_rate = base * np.exp(0.45 * latent) / np.exp(0.45 ** 2 / 2) * (1 + urgency * (P.y.values >= 3))
    true_rate = np.clip(true_rate, 0, 0.5)
    pos_w = 1 / np.log2(np.arange(2, K + 2))
    for _ in range(sessions):
        open_ = raised < P.goal.values
        if not open_.any():
            break
        if pol == "random":
            s = rng.rand(n)
        elif pol == "appeal":
            s = appeal + 1e-6 * rng.rand(n)
        else:
            prior = np.clip(base * appeal / 0.38, 1e-4, 0.5)   # 0.38 = mean Pawpularity / 100
            a0, b0 = prior * strength, (1 - prior) * strength
            conv = rng.beta(a0 + gifts, b0 + np.maximum(views - gifts, 0))
            if pol == "ts":
                s = conv
            else:
                need = need_weight(P.p_long.values, appeal, raised / P.goal.values, fair, finish)
                s = conv * np.power(np.maximum(need, 1e-9), lam)
        s = np.where(open_, s, -np.inf)
        top = np.argsort(-s)[:K]
        seen = rng.rand(K) < pos_w
        idx = top[seen]
        views[idx] += 1
        give = rng.rand(len(idx)) < true_rate[idx]
        amt = rng.lognormal(np.log(25), 0.6, give.sum())
        gi = idx[give]
        gifts[gi] += 1
        np.add.at(raised, gi, amt)
        raised = np.minimum(raised, P.goal.values)
    long = P.y.values >= 3
    return dict(funds=float(raised.sum()), long_share=float(raised[long].sum() / max(raised.sum(), 1)),
                pct_funded=float((raised >= P.goal.values).mean()),
                pct_long_funded=float((raised[long] >= P.goal.values[long]).mean()),
                gini=gini(raised), min_quartile_share=float(np.sort(raised)[: n // 4].sum() / max(raised.sum(), 1)))


if __name__ == "__main__":
    tr, _ = load_adoption()
    oof = np.load(ART / "oof_need_deploy.npy")
    X = pd.read_parquet(ART / "deploy_X.parquet")
    df = tr.assign(p_long=oof[:, 3] + oof[:, 4], appeal=X["appeal"].values, y=tr.AdoptionSpeed.values)
    df["goal"] = goals(df, oof)
    rng = np.random.RandomState(1)
    runs = []
    for rep in range(5):
        P = df.iloc[rng.choice(len(df), 300, replace=False)].reset_index(drop=True)
        for urg, rr in ((0.0, 0.47), (0.3, 0.47), (0.0, 1.0)):
            for name, kw in [("Random order", dict(pol="random")), ("Sort by photo appeal", dict(pol="appeal")),
                             ("Thompson sampling, no need term", dict(pol="ts")),
                             ("PawPledge: need-aware TS (lambda 0.5)", dict(pol="need", lam=0.5)),
                             ("PawPledge: need-aware TS (lambda 1)", dict(pol="need", lam=1.0)),
                             ("PawPledge: need-aware TS (lambda 2)", dict(pol="need", lam=2.0)),
                             ("PawPledge: lambda 1, no finish bonus", dict(pol="need", lam=1.0, finish=0.0)),
                             ("PawPledge: lambda 1, no fairness boost", dict(pol="need", lam=1.0, fair=0.0))]:
                r = simulate(P=P, urgency=urg, seed=rep, r=rr, **kw)
                r.update(policy=name, urgency=urg, rep=rep, appeal_r=rr)
                runs.append(r)
    R = pd.DataFrame(runs)
    agg = R.groupby(["appeal_r", "urgency", "policy"], sort=False)[["funds", "long_share", "pct_long_funded", "pct_funded", "gini",
                                                         "min_quartile_share"]].mean()
    print(agg.round(3).to_string())
    R.to_csv(ART / "ranking_sim_runs.csv", index=False)
    main = agg.loc[(0.47, 0.0)].reset_index()
    chosen = dict(lam=1.0)
    table = [dict(policy=r.policy, funds=r.funds, long_share=r.long_share, pct_long_funded=r.pct_long_funded,
                  gini=r.gini) for r in main.itertuples()]
    ref = [t["funds"] for t in table if t["policy"] == "Sort by photo appeal"][0]
    for t in table:
        t["rel_funds"] = t["funds"] / ref
    keep = [t for t in table if t["policy"] in ("Random order", "Sort by photo appeal", "Thompson sampling, no need term",
                                                "PawPledge: need-aware TS (lambda 1)")]
    json.dump(dict(table=keep, full=table, chosen=CFG["ranking"]), open(ART / "ranking_sim.json", "w"), indent=1)
