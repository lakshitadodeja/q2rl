"use strict";
const d=window.EXPERIMENT, $=id=>document.getElementById(id);
const colors=["#00798a","#ac4d2d","#76509a"], visible=new Set([0,1,2]);
const fmt=(x,k=0)=>x==null?"N/A":x.toLocaleString("en-US",{minimumFractionDigits:k,maximumFractionDigits:k});
const pct=(x,k=1)=>x==null?"N/A":fmt(100*x,k)+"%";
function el(tag,text,cls){
  const n=document.createElement(tag);
  if(text!=null)n.textContent=text;
  if(cls)n.className=cls;
  return n;
}
function sv(tag,attrs={}){
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [key,value] of Object.entries(attrs))n.setAttribute(key,value);
  return n;
}
function table(id,headers,rows){
  const t=el("table"), head=el("thead"), body=el("tbody"), top=el("tr");
  for(const h of headers){const c=el("th",h);c.scope="col";top.append(c);}
  head.append(top);
  for(const row of rows){const tr=el("tr");for(const v of row)tr.append(el("td",v??"N/A"));body.append(tr);}
  t.append(head,body);$(id).replaceChildren(t);
}
function link(title,path){const a=el("a",title);a.href=path;a.download="";return a;}
$("lede").textContent="All three seeds completed 500,000 training steps and scored 20/20 at the last scheduled evaluation, at 480,000 steps. They first reached 100% at 80,000–100,000 steps.";
for(const r of d.summary){
  const a=el("article");a.style.borderTop="3px solid "+colors[r.seed];
  a.append(el("span","Seed "+r.seed+" · final evaluated success"),el("strong",pct(r.final_success,0)),
           el("span","First 100% at "+fmt(r.first_100)+" steps · "+fmt(r.training_hours,2)+" hours"));
  $("overview").append(a);
  const label=el("label"), input=el("input"), name=el("span"," Seed "+r.seed);
  name.style.color=colors[r.seed];input.type="checkbox";input.checked=true;input.dataset.seed=r.seed;
  label.append(input,name);$("selection").append(label);
  input.addEventListener("change",()=>{if(input.checked)visible.add(r.seed);else visible.delete(r.seed);draw();});
}
table("summary-table",["Seed","Initial success","Final @ 480k","Maximum","First ≥90%","First 100%",
  "Last five mean","Last five SD (pp)","Initial BC","Final BC","Initial length","Final length","Training steps","Hours"],
  d.summary.map(r=>[r.seed,pct(r.initial_success),pct(r.final_success),pct(r.maximum_success),
    fmt(r.first_90),fmt(r.first_100),pct(r.last5_mean),fmt(r.last5_sd*100,1),pct(r.initial_bc),
    pct(r.final_bc),fmt(r.initial_length,1),fmt(r.final_length,1),fmt(r.training_target),fmt(r.training_hours,2)]));

function chart(c){
  const card=el("article",null,"chart"), readout=el("p","Hover or focus a point for its value.","readout");
  readout.setAttribute("aria-live","polite");
  const plot=sv("svg",{viewBox:"0 0 760 310",role:"group","aria-label":c.title});
  const data=d.evaluations.filter(p=>Number.isFinite(p[c.metric])), stats=d.stats.filter(p=>p.metric===c.metric);
  const showMean=c.statsOnly||["bc","length"].includes(c.key), vals=data.map(p=>p[c.metric]*c.scale);
  const min=Math.min(...vals),max=Math.max(...vals),pad=(max-min)*.09||1;
  const [lo,hi]=c.limits||[min-pad,max+pad], l=64,r=735,t=23,b=247;
  const X=x=>l+(r-l)*x/500000, Y=v=>b-(b-t)*(v-lo)/(hi-lo);
  function txt(value,attrs){const n=sv("text",attrs);n.textContent=value;return n;}
  for(let i=0;i<=4;i++){
    const v=lo+i*(hi-lo)/4;
    plot.append(sv("line",{x1:l,x2:r,y1:Y(v),y2:Y(v),stroke:"#dce4ea"}),
      txt(fmt(v)+(c.scale===100?"%":""),{x:l-9,y:Y(v)+5,"text-anchor":"end"}));
  }
  for(let i=0;i<=5;i++)plot.append(txt(i*100+"k",{x:X(i*100000),y:b+21,"text-anchor":"middle"}));
  plot.append(txt("Online Environment Steps",{x:(l+r)/2,y:b+50,"text-anchor":"middle"}));
  const legend=[];
  if(showMean&&stats.length){
    const up=stats.map(p=>[X(p.online_step),Y(Math.min(hi,(p.mean+p.sd)*c.scale))]);
    const down=[...stats].reverse().map(p=>[X(p.online_step),Y(Math.max(lo,(p.mean-p.sd)*c.scale))]);
    plot.append(sv("polygon",{points:[...up,...down].map(v=>v.join(",")).join(" "),fill:"#7895a3",opacity:".25"}));
    legend.push("Three-seed mean ±1 sample SD");
  }
  if(c.metric==="success_rate"){
    plot.append(sv("line",{x1:l,x2:r,y1:Y(d.baseline*100),y2:Y(d.baseline*100),stroke:"#586c78","stroke-dasharray":"4 5"}));
    legend.push("Dotted: DP alone (53.33%)");
  }
  function trace(rows,value,color,label,format,seed){
    const path=rows.map((p,i)=>(i?"L":"M")+X(p.online_step)+","+Y(value(p))).join(" ");
    plot.append(sv("path",{d:path,fill:"none",stroke:color,"stroke-width":2,"data-seed":seed}));
    for(const p of rows){
      const pt=sv("circle",{cx:X(p.online_step),cy:Y(value(p)),r:4,fill:color,stroke:"white","stroke-width":1,tabindex:0,class:"trace-point"});
      const message=label+" · "+fmt(p.online_step)+" steps · "+format(p);
      const title=sv("title");title.textContent=message;pt.append(title);pt.setAttribute("aria-label",message);
      for(const evt of ["pointerenter","focus","click"])pt.addEventListener(evt,()=>readout.textContent=message);
      plot.append(pt);
    }
  }
  const display=v=>c.scale===100?pct(v,2):fmt(v,2);
  if(!c.statsOnly)for(const seed of visible)
    trace(data.filter(r=>r.seed===seed),p=>p[c.metric]*c.scale,colors[seed],"Seed "+seed,p=>display(p[c.metric]),seed);
  if(showMean)trace(stats,p=>p.mean*c.scale,"#182f40","Mean",
    p=>display(p.mean)+" ± "+fmt(p.sd*c.scale,2)+(c.scale===100?" pp":"")+" (n="+p.n+")","mean");
  const exports=el("div",null,"exports");
  exports.append(link("PNG","figures/"+c.key+".png"),link("Vector PDF","figures/"+c.key+".pdf"),
                 link("Data CSV",showMean?"data/cross_seed.csv":"data/evaluations.csv"));
  card.append(el("h3",c.title),plot);
  if(legend.length)card.append(el("p",legend.join(" · "),"readout"));
  card.append(readout,exports);
  return card;
}
function draw(){
  $("success-charts").replaceChildren(...d.charts.filter(c=>c.key.startsWith("success")).map(chart));
  $("behavior-charts").replaceChildren(...d.charts.filter(c=>!c.key.startsWith("success")).map(chart));
}
draw();
for(const r of d.base){
  const row=el("div",null,"screen-row"+(r.chosen==="yes"?" chosen":"")),track=el("div",null,"track"),bar=el("b");
  bar.style.width=100*r.success_rate+"%";track.append(el("i"),bar);
  row.title="Epoch "+r.epoch+": "+r.successes+"/"+r.episodes+" ("+pct(r.success_rate,2)+")";
  row.append(el("span","Epoch "+r.epoch),track,el("span",pct(r.success_rate,2)+" · "+r.successes+"/"+r.episodes));
  $("base-grid").append(row);
}
function filter(){
  const seed=$("seed-filter").value;
  const rows=d.evaluations.filter(p=>seed==="all"||String(p.seed)===seed);
  $("eval-count").textContent=rows.length+" evaluations";
  table("eval-table",["Seed","Online step","Success","BC share","Length","RL Q","BC Q","Return","Part","Slurm job"],
    rows.map(p=>[p.seed,fmt(p.online_step),pct(p.success_rate),pct(p.bc_action_fraction,2),fmt(p.avg_episode_length,1),
                 fmt(p.rl_q,2),fmt(p.bc_q,2),fmt(p.average_return,2),p.part,p.slurm_job]));
}
$("seed-filter").addEventListener("change",filter);filter();
table("run-table",["Seed / part","Slurm job","GPU","State","Exit","Start","End","Hours","Range","Resume counter","Actual interactions"],
  d.jobs.map(j=>[j.seed+" / "+j.part,j.slurm_job,j.gpu,j.status,j.exit_code,j.start,j.end,
    fmt(j.elapsed_hours,2),j.online_steps,fmt(j.resume_online_step),fmt(j.env_interactions)]));
$("resume-details").textContent=d.jobs.filter(j=>j.resume_note).map(j=>"Seed "+j.seed+": "+j.resume_note).join(" ");
$("sources").textContent="Seed 0 source commit: "+d.public_commit+" · Oscar training commit: "+d.training_commit+
  " · Oscar snapshot: "+d.snapshot+" · Base checkpoint SHA256: "+d.checkpoint_sha;
