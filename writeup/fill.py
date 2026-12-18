"""Fill writeup/template.md with numbers from artifacts/ -> writeup/writeup.md (and print the word count)."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import ART  # noqa: E402

abl = pd.read_csv(ART / "need_ablation.csv", index_col=0)
row = lambda prefix: abl.loc[[i for i in abl.index if i.startswith(prefix)][0]]  # noqa: E731
need = json.load(open(ART / "need_summary.json"))["need"]
ap = pd.read_csv(ART / "appeal_exp.csv", index_col=0)["rmse"]
ex = json.load(open(ART / "export_summary.json"))["parity"]
fe = pd.read_csv(ART / "appeal_flag_effects.csv").set_index("flag")
pair = json.load(open(ART / "appeal_extra.json"))["pairwise"]
runs = pd.read_csv(ART / "ranking_sim_runs.csv")
main = runs[(runs.appeal_r == 0.47) & (runs.urgency == 0.0)].groupby("policy").mean(numeric_only=True)
ours = main.loc["PawPledge: need-aware TS (lambda 1)"]
cfg = {i["key"]: i["value"] for i in json.load(open(ROOT / "src" / "web_cfg.json"))["cost_model"]["inputs"]}
cat = json.load(open(ROOT / "web" / "data" / "catalog.json", encoding="utf-8"))

# cost model, same formula as the Impact page
v = cfg
donors = v["users"] * v["conv"] / 100
gross = donors * v["gift"] + donors * v["guardian_share"] / 100 * v["guardian_amt"] + donors * v["gift"] * v["match_rate"] / 100
fees = gross * v["fee_pct"] / 100
gb = (v["users"] * v["shelter_share"] / 100 * v["model_mb"] + v["users"] * v["pages"] * v["page_mb"]) / 1024
hosting_usd = v["base_usd"] + max(0, gb - v["free_gb"]) * v["usd_per_gb"] + v["users"] * v["api_calls"] / 1e6 * v["usd_per_m_calls"]
hosting_rm = hosting_usd * v["fx"]

# worked example: the highest-risk dog in the demo catalog, goal computed exactly as the app does
import numpy as np  # noqa: E402
from common import CLASS_DAYS  # noqa: E402
from ranking_sim import goals  # noqa: E402
pets = pd.DataFrame(cat["pets"])
pets["p_long"] = pets.probs.apply(lambda q: q[3] + q[4])
expl = pets[(pets.Type == 1) & (pets.Sterilized == 2) & (pets.Health == 1)].sort_values("p_long").iloc[-1]
P = np.array([expl.probs])
ex_days = int(np.clip(np.round(P @ CLASS_DAYS), 7, 90)[0])
ex_goal = int(goals(pd.DataFrame([expl]), P)[0])
daily = json.load(open(ROOT / "src" / "web_cfg.json"))["costs"]
d = daily["food_per_day"]["dog"][str(int(expl.MaturitySize))] + daily["overhead_per_day"]
ex_gift = int(round(d * 7))
print("example pet", expl.Name, expl.id, ex_days, "days, goal", ex_goal)
stu = [k for k in ap.index if k.startswith("student pe_s") and "distillation" in k][0]
tea = [k for k in ap.index if k.startswith("teacher") and "blend" in k][0]
ctx = dict(
    ex_goal=ex_goal, ex_days=ex_days, ex_gift=ex_gift,
    b0_mae=row("B0").mae_days, b1_qwk=row("B1").qwk, b1_auc=row("B1").auc_long, b1_mae=row("B1").mae_days,
    m3_qwk=row("M3").qwk, m3_auc=row("M3").auc_long, m3_mae=row("M3").mae_days,
    m4_qwk=row("M4").qwk, m4_auc=row("M4").auc_long, m4_mae=row("M4").mae_days,
    m5_qwk=row("M5").qwk, m5_auc=row("M5").auc_long, m5_mae=row("M5").mae_days, ece=need["ece_long"],
    n_unl=int(stu.split("+")[-1].split()[0]) if "+" in stu else 18510,
    base_rmse=ap["baseline: predict mean"], flags_rmse=ap["baseline: ridge on 12 hand-labelled flags"],
    teacher_rmse=ap[tea], student_rmse=ap[stu], pair=pair["pe_s_distilled"], blur=fe.loc["Blur", "effect"],
    rho=need["spearman_appeal_speed"], rho_p=max(need["spearman_p"], 1e-300),
    sim_funds_vs_appeal=ours.funds / main.loc["Sort by photo appeal"].funds - 1, sim_long=ours.long_share,
    sim_long_appeal=main.loc["Sort by photo appeal"].long_share,
    sim_cost_vs_ts=1 - ours.funds / main.loc["Thompson sampling, no need term"].funds,
    ours_long_funded=ours.pct_long_funded,
    nofin_long_funded=main.loc["PawPledge: lambda 1, no finish bonus"].pct_long_funded,
    nofair_long=main.loc["PawPledge: lambda 1, no fairness boost"].long_share,
    model_mb=ex["size_mb"], forecaster_mb=round((ROOT / "web" / "models" / "forecaster.json").stat().st_size / 1e6, 1),
    gb=gb, calls=int(v["users"] * v["api_calls"]), hosting_rm=hosting_rm, gross=gross, fees=fees,
    cost_share=hosting_rm / gross,
)
t = (ROOT / "writeup" / "template.md").read_text(encoding="utf-8")
out = re.sub(r"\{(\w+)(:[^}]*)?\}", lambda m: format(ctx[m.group(1)], (m.group(2) or ":")[1:]), t)
(ROOT / "writeup" / "writeup.md").write_text(out, encoding="utf-8")
words = len(re.findall(r"[A-Za-z0-9][\w'.,%-]*", re.sub(r"\|[-| ]+\|", "", out)))
print("writeup.md written,", words, "words (limit 1,500)")
