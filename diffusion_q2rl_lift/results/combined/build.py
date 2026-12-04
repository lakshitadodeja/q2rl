"""Build data and figures from the read-only Seed 0 checkout and an Oscar snapshot."""
from pathlib import Path
import json
import math
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "seed0"
SNAP = Path(sys.argv[1]).resolve()
DATA, FIG = HERE/"data", HERE/"figures"
for folder in (DATA, FIG):
    folder.mkdir(exist_ok=True)
meta = json.loads((SNAP/"snapshot.json").read_text(encoding="utf-8"))
paths = json.loads((SNAP/"path_map.json").read_text(encoding="utf-8"))
assert meta["q2rl_commit"] == "fb2e17a6a82c8cef82ab6576c711b8021c591029"
assert meta["sha256"] == "6481c97eca9166122191e6bd3a59ea037060a1b321d6e4722935aeba3c0cb2a0"
public_commit = "eba52390d092dd20fbf66736de44b53a62e654f5"
metrics = dict(success_rate="success_rate",bc_action_fraction="bc_actions",
               avg_episode_length="average_traj_length",rl_q="rl_q",bc_q="bc_q",
               average_return="average_return")
jobspec = {9623807:(1,1),9623808:(1,2),9623809:(2,1),9623810:(2,2)}
jobs = []
for j in pd.read_csv(PUBLIC/"q2rl_dp_lift_seed0_jobs.csv").to_dict("records"):
    jobs.append({**j,"seed":0,"status":"Completed (published)","exit_code":None,
                 "resume_online_step":None,"final_online_counter":None,
                 "env_interactions":None,
                 "resume_note":"Resumed from Part 1 end state; 16 unfinished transitions omitted. Exact internal step unavailable." if j["part"]==2 else None})
resumed = {}
for line in meta["sacct"].splitlines():
    jid,status,code,start,end,secs,node=line.split("|")
    jid=int(jid)
    seed,part=jobspec[jid]
    log=(SNAP/f"slurm_logs/rm-q2rl-dp-{jid}.out").read_text(encoding="utf-8",errors="replace")
    gpu=re.search(r"^(.+), \d+ MiB\s*$",log,re.M)[1].strip()
    final,dropped=[int(x) for x in re.findall(r"saved resume state: next step (\d+), (\d+) partial",log,re.I)[-1]]
    assert status=="COMPLETED" and code=="0:0" and "training complete!" in log and "FULL RUN DONE" in log
    resume=re.search(r"RESUMED from .*?next online-loop step (\d+).*?dropped (\d+)",log)
    counter=int(resume[1])-20000 if resume else None
    if resume:
        resumed[seed]=counter
        first=next(j for j in jobs if j["seed"]==seed and j["part"]==1)
        assert counter==first["final_online_counter"]
        assert final==520000
    denominator=319999 if part==1 else 520000-int(resume[1])
    assert re.search(rf"(?<!\d){denominator}/{denominator}\s+\[",log)
    interactions=300000 if part==1 else denominator
    jobs.append(dict(seed=seed,part=part,slurm_job=jid,status=status,exit_code=code,
                     online_steps="0–300k planned" if part==1 else f"{counter:,}–500k counter",
                     start=start,end=end,elapsed_hours=int(secs)/3600,node=node,gpu=gpu,
                     resume_online_step=counter,final_online_counter=final-20000,
                     env_interactions=interactions,final_unfinished_transitions=dropped,
                     resume_note=f"{resume[2]} unfinished transitions omitted at resumption." if resume else None))

def parse(path,seed,part,job,source):
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        row=json.loads(text)
        if "evaluation/success_rate" not in row:
            continue
        yield dict(seed=seed,part=part,slurm_job=job,online_step=row["step"]-30000,
                   logged_step=row["step"],source=source,source_line=line,
                   **{k:row.get("evaluation/"+v) for k,v in metrics.items()})

rows=[]
for part,job in [(1,9539649),(2,9550900)]:
    name=f"metrics_part{part}_job{job}.jsonl"
    rows.extend(parse(PUBLIC/name,0,part,job,f"seed0/{name}"))
seed0=pd.DataFrame(rows).sort_values("online_step")
published=pd.read_csv(PUBLIC/"q2rl_dp_lift_seed0_eval.csv").sort_values("online_step")
assert len(seed0)==len(published)==25
assert seed0.online_step.tolist()==published.online_step.tolist()
assert seed0.slurm_job.tolist()==published.slurm_job.tolist()
for name,tolerance in dict(success_rate=0,bc_action_fraction=.000051,avg_episode_length=.0501,
                           rl_q=.00501,bc_q=.00501,average_return=.00501).items():
    assert (seed0[name].to_numpy()-published[name].to_numpy()).__abs__().max()<=tolerance,name
for remote,local in paths.items():
    match=re.search(r"/full-(\d+)/.*?/metrics.jsonl$",remote)
    if match and (job:=int(match[1])) in jobspec:
        seed,part=jobspec[job]
        rows.extend(parse(SNAP/local,seed,part,job,f"Oscar/{remote}"))
audit=pd.DataFrame(rows).sort_values(["seed","online_step","part","source","source_line"])
audit["include"]=True
audit["selection"]="observed"
for seed,point in resumed.items():
    mask=audit.seed.eq(seed)&audit.part.eq(1)&audit.online_step.ge(point)
    audit.loc[mask,["include","selection"]]=[False,"superseded after resume"]
dups=audit[audit.include].duplicated(["seed","online_step"],keep="last")
audit.loc[dups[dups].index,["include","selection"]]=[False,"duplicate; later observation selected"]
evals=audit[audit.include].copy()
evals["q_gap"]=evals.rl_q-evals.bc_q
expected=list(range(0,500000,20000))
coverage={}
summary=[]
for seed,d in evals.groupby("seed"):
    coverage[str(seed)]=dict(missing=sorted(set(expected)-set(d.online_step)),
                             unexpected=sorted(set(d.online_step)-set(expected)),n=len(d))
    first,last=d.iloc[0],d.iloc[-1]
    num=lambda t: d.loc[d.success_rate.ge(t),"online_step"].min()
    summary.append(dict(seed=int(seed),initial_success=first.success_rate,final_success=last.success_rate,
                        final_evaluation_step=int(last.online_step),maximum_success=d.success_rate.max(),
                        first_90=num(.9),first_100=num(1),last5_mean=d.success_rate.tail(5).mean(),
                        last5_sd=d.success_rate.tail(5).std(ddof=1),initial_bc=first.bc_action_fraction,
                        final_bc=last.bc_action_fraction,initial_length=first.avg_episode_length,
                        final_length=last.avg_episode_length,training_target=500000,
                        training_hours=sum(j["elapsed_hours"] for j in jobs if j["seed"]==seed)))
assert set(evals.seed)=={0,1,2}
assert all(not v["missing"] and not v["unexpected"] for v in coverage.values())
stats=[]
for metric in metrics:
    pivot=evals.pivot(index="online_step",columns="seed",values=metric).reindex(columns=[0,1,2]).dropna()
    stats.extend(dict(metric=metric,online_step=int(step),mean=r.mean(),sd=r.std(ddof=1),n=3)
                 for step,r in pivot.iterrows())
stats=pd.DataFrame(stats)
base=pd.read_csv(HERE.parents[1]/"base_policy_eval/dp_base_exec1_screen.csv")
base["success_rate"]=base.successes/base.episodes
baseline=base.loc[base.epoch.eq(8),"success_rate"].item()
for name,table in dict(evaluations=evals,evaluation_provenance=audit,summary=pd.DataFrame(summary),
                       cross_seed=stats,jobs=pd.DataFrame(jobs),base_policy=base).items():
    table.to_csv(DATA/f"{name}.csv",index=False)

colors=["#00798a","#ac4d2d","#76509a"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42})
plots=[
 ("success","Evaluation Success Rate","success_rate","Success Rate (%)",100,(0,100),False),
 ("success_mean","Mean Evaluation Success Rate","success_rate","Success Rate (%)",100,(0,100),True),
 ("bc","BC Action Selection Ratio","bc_action_fraction","BC Action Ratio (%)",100,(0,100),False),
 ("rl_q","RL Action Q Value","rl_q","RL Action Q Value",1,None,False),
 ("bc_q","BC Action Q Value","bc_q","BC Action Q Value",1,None,False),
 ("q_gap","RL Action Q Minus BC Action Q","q_gap","Q Value Difference",1,None,False),
 ("length","Average Episode Length","avg_episode_length","Episode Length (steps)",1,(0,300),False),
 ("return","Average Episode Return","average_return","Average Episode Return",1,None,False),
]
for key,title,metric,ylabel,scale,limits,only_stats in plots:
    fig,ax=plt.subplots(figsize=(8.3,4.35),layout="constrained")
    s=stats[stats.metric.eq(metric)]
    if not only_stats:
        for seed,d in evals.groupby("seed"):
            ax.plot(d.online_step,d[metric]*scale,label=f"Seed {seed}",color=colors[seed],
                    marker=["o","s","D"][seed],ms=3.6,lw=1.55,clip_on=False)
    if only_stats or key in ("bc","length"):
        ax.plot(s.online_step,s["mean"]*scale,label="Three-seed mean",color="#182f40",lw=2,marker=".",clip_on=False)
        ax.fill_between(s.online_step,(s["mean"]-s.sd)*scale,(s["mean"]+s.sd)*scale,
                        color="#4e7281",alpha=.18,label="±1 sample SD",zorder=0)
    if metric=="success_rate":
        ax.axhline(baseline*100,ls=":",color="#49596a",label="DP alone · 53.33% (16/30)")
    ax.set(title=title,xlabel="Online Environment Steps",ylabel=ylabel,xlim=(-8000,500000),ylim=limits)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x/1000:g}k"))
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False,fontsize=8,loc="lower right" if scale==100 else "best")
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"{key}.{ext}",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def records(frame):
    return json.loads(frame.to_json(orient="records",double_precision=15))

payload=dict(snapshot=meta["captured_at"],public_commit=public_commit,
             training_commit=meta["q2rl_commit"],checkpoint_sha=meta["sha256"],
             baseline=baseline,evaluations=records(evals),stats=records(stats),
             summary=records(pd.DataFrame(summary)),jobs=records(pd.DataFrame(jobs)),
             coverage=coverage,base=records(base),resumed=resumed,
             charts=[dict(key=k,title=t,metric=m,label=y,scale=sc,limits=l,statsOnly=o)
                     for k,t,m,y,sc,l,o in plots])
(HERE/"results.js").write_text("window.EXPERIMENT = "+json.dumps(payload,ensure_ascii=False,allow_nan=False)+";\n",encoding="utf-8")
(DATA/"sources.json").write_text(json.dumps(dict(public_commit=public_commit,
    public_files=["seed0/q2rl_dp_lift_seed0_eval.csv","seed0/metrics_part1_job9539649.jsonl",
                  "seed0/metrics_part2_job9550900.jsonl","seed0/q2rl_dp_lift_seed0_jobs.csv",
                  "base_policy_eval/dp_base_exec1_screen.csv"],
    oscar_snapshot=SNAP.name,captured_at=meta["captured_at"],oscar_training_commit=meta["q2rl_commit"],
    robomimic_commit=meta["robomimic_commit"],checkpoint_sha256=meta["sha256"],
    raw_step_offset=30000,resume_loop_offset=20000,coverage=coverage,
    duplicate_rule="Keep latest stage then latest row; retain superseded observations in evaluation_provenance.csv."),
    indent=2,ensure_ascii=False),encoding="utf-8")
print(pd.DataFrame(summary).to_string(index=False))
print("Coverage:",coverage,"excluded:",int((~audit.include).sum()))
