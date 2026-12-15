"use strict";

const $ = id => document.getElementById(id);
const data = JSON.parse($("portfolio-data").textContent);
const review = data.comparison;
const retrieval = data.studies.find(study=>study.ranking);
const cases = retrieval.ranking.cases;
const esc = v => String(v).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const fmt = (v, digits=2) => v == null ? "Unavailable" : v.toFixed(digits);
const signed = (v, digits=2) => (v < 0 ? "−" : v > 0 ? "+" : "") + fmt(Math.abs(v), digits);
const count = n => n.toLocaleString("en-US");
const icons = {
  info:"M12 21a9 9 0 1 1 0-18 9 9 0 1 1 0 18 M12 11v5 M12 8v.2",
  sort:"M8 4v16m-4-4 4 4 4-4 M16 20V4m-4 4 4-4 4 4",
  overview:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  studies:"M12 3 2 8l10 5 10-5z M2 12l10 5 10-5 M2 16l10 5 10-5",
  evaluation:"M3 3v18h18 M8 16V9 M13 16V5 M18 16v-4",
  book:"M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5Q16 3 12 6v14",
  history:"M3 5v5h5 M3 10a9 9 0 1 1 1 7 M12 7v5l3 2",
  check:"m5 12 4 4L19 6", cross:"m6 6 12 12M18 6 6 18", right:"m9 6 6 6-6 6",
  arrow:"M3 12h17m-6-6 6 6-6 6",
  shield:"M12 2 4 5v6q0 7 8 11 8-4 8-11V5z M8 11l3 3 5-5",
  trace:"M2 12h5l4-9 3 18 3-9h5",
  repeat:"M3 10V7h17l-4-4 M21 14v3H4l4 4",
  table:"M3 4h18v16H3z M3 10h18 M3 15h18 M10 10v10",
};
function icon(name) {
  return `<svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
}
function table(title, headers, rows, columnGroups=[]) {
  const groupRow=columnGroups.length?`<tr><th rowspan="2" scope="col">${headers[0]}</th>${columnGroups.map(([label,n])=>`<th scope="colgroup" colspan="${n}">${label}</th>`).join("")}</tr>`:"";
  return `<div class="scroll${headers.length>=4?" wide":""}" role="region" aria-label="${esc(title)}" tabindex="0">
    <table><caption class="sr">${esc(title)}</caption>
    <thead>${groupRow}<tr>${headers.slice(groupRow?1:0).map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(([key,...values])=>`<tr><th scope="row">${key}</th>${values.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const disclosure = (label, body) => `<details class="data"><summary>${icon("table")}${label}</summary>${body}</details>`;
const caption = content => `<p class="caption">${content}</p>`;

const legend = (a,b,style="marks") => `<div class="legend ${style}"><span><i class="ref"></i>${a}</span><span><i class="cand"></i>${b}</span></div>`;
function paired(a,b,max=100) {

  return `<span class="track" aria-hidden="true" style="--a:${a/max*100}%;--b:${b/max*100}%">
    <i class="connector"></i><i class="ref"></i><i class="cand"></i></span>`;
}

const componentPages = {
  retrieval:"Retrieval & Ranking", context:"Context Construction & Grounding", workflow:"Workflow Reliability",
  graphs:"Graph Generation", models:"Model Selection", prompts:"Prompt Engineering"
};
const applicationPages = {
  configuration:"Configuration & Benchmark", deterministic:"Deterministic Evaluation", semantic:"Semantic Evaluation & Response Quality",
  evidence:"Retrieval & Evidence", performance:"Performance & Resources", cases:"Case Analysis", assessment:"Comparative Assessment"
};
const pages = {overview:"Overview",...componentPages,...applicationPages,methods:"Methodology",history:"Evaluation History"};
const heading = intro => `<h1>${esc(pages[state.page])}</h1><p class="intro">${intro}</p>`;
const jump = (page,text,options) => `<a href="${esc(link(page,options))}">${esc(text)}</a>`;
const sectionTitle = text => `<h2 class="section-title">${text}</h2>`;
const notes = rows => `<dl>${rows.map(([title,text])=>`<div><dt>${title}</dt><dd>${text}</dd></div>`).join("")}</dl>`;
const grid = (...items) => `<div class="grid">${items.join("")}</div>`;
const stack = (...items) => `<div class="stack">${items.join("")}</div>`;

const deliveryNote="Useful delivery counts turns with assistant text or a graph. Correctness and relevance are assessed separately.";
const definitions = {
  application:"Reflex records time from application submit to presentation. Browser rendering and transport outside the application are excluded. Model-client probes start at dispatch.",
  package:"These results compare complete configurations. Several roles and workflow behaviors changed together, so differences cannot be attributed to one model or provider.",
  client:"Model-client latency starts at dispatch. Time to first visible text ends at the first visible chunk. Completion latency ends at the last response. Chunk timing cannot resolve individual token latency.",
  checks:"Pass rate divides passes by passes plus failures. Each submission may have several checks, including advisory observations. Missing and inapplicable checks are excluded.",
  repeated:"Pass³ counts whole tasks passing all three trials. A failure in any trial rules out confirmation. Coverage counts tasks with three pass or fail verdicts.",
  supportReview:"The Trial 1 review used paired responses, preceding turns, admitted evidence and graph references. Reviewers saw masked labels without serving or timing details. AI-assisted interpretations remain provisional. No automated scores were assigned.",

  median:"P50 is the median eligible time for this configuration. For an even count, the two middle values are averaged.",
  p90:"90% of eligible times are at or below this nearest-rank value. Requires at least 20 observations per configuration.",
  max:"The longest observed time in the selected population for this configuration.",
  change:"Percentage change from the historical statistic to the mixed-provider statistic. Negative means faster. This differs from the median of paired changes.",
  population0:"Both configurations delivered useful output of the same type. Includes 21 answer pairs and 9 graph pairs.",
  population1:"Both configurations delivered a text answer with a recorded time to first useful output.",
  population2:"Both configurations delivered a graph. Timing measures presentation, independent of graph relevance.",
  population3:"Final outcome times for the same 30 pairs with matching useful outputs. Notices are excluded.",
  population4:"Both configurations reached the same outcome, including matching notices.",
  population5:"All corresponding submitted turns, including seven changed outcomes. Six skipped follow-ups have no paired time.",
  coverage:"Required-point coverage@10 is the share of required points supported by a reviewed witness in the first ten ranked sources. It measures retrieval before clipping or admission. The chart averages nine eligible cases.",
  precision:"Weighted Precision@10 gives relevant, partial and irrelevant sources 1, 0.5 and 0 points. Divide by ten even when fewer sources return. All returned top-ten positions need labels.",
  recall:"For each case, recall is the share of the benchmark’s expected sources, concepts or relations found anywhere in the returned set. Higher is better. This measure has no top-ten cutoff.",
  cost:"One warm retrieval call per configuration and case. Seconds exclude initialization, evidence normalization, scoring and application delivery. Lower is faster.",
  support:"The reviewer checked five required points on fixed candidates after formatting and clipping. The separate negative control checks that absent evidence stays unsupported.",
  focus:"Six fixed positive graph replays with focal evidence. A successful edit removed unrelated branches while retaining the supported directed family relation. This is independent of generated map relevance.",
  useful:"From application submit to the first nonblank assistant text, including streamed text, or a displayed graph. System notices do not count. A visible graph can still fail the task. Matched times require the same useful output class.",
  terminal:"From Reflex submit to final application delivery, including notices. In comparison mode the summary uses 30 same-class useful pairs. All structural pairs also include changed outcomes.",
  delivery:"Turns with a first-useful event divided by all planned turns. Conditional follow-ups skipped after an earlier branch stay in the denominator. Higher means wider coverage.",
  tail:"Nearest-rank 90th percentile of observed times. Lower means faster delivery at the tail. At least 20 eligible observations are required for each population.",
  paired:"Subtract the reference time from its corresponding candidate time before taking the median. Negative changes mean faster delivery. This can differ from subtracting the two configuration medians.",
  tokens:"Only provider attempts with recorded token usage contribute to subtotals. Reasoning is included in completion. Missing records prevent a total-cost or token-savings claim.",
  latency:"Times start at submit. Lower medians indicate faster delivery among recorded events. Missing events stay in coverage counts.",
  relative:"Percent change in configuration medians relative to the historical median. This descriptive whole-package change differs from the median of the paired differences."
};
function info(key, label) {
  return `<button class="info" data-tip="${key}" aria-label="About ${esc(label)}" aria-expanded="false">${icon("info")}</button>`;
}
function explain(label,description) {
  return `<button class="info" data-help="${esc(description)}" aria-label="About ${esc(label)}" aria-expanded="false">${icon("info")}</button>`;
}
const tip = $("tip");
let currentTip;
function closeTip() {
  if (!currentTip) return;
  currentTip.setAttribute("aria-expanded","false");
  currentTip.removeAttribute("aria-describedby");
  currentTip=null;
  tip.hidden=true;
}
function showTip(button) {
  closeTip();
  currentTip=button;
  tip.textContent=button.dataset.help||definitions[button.dataset.tip];
  tip.hidden=false;
  button.setAttribute("aria-describedby","tip");
  button.setAttribute("aria-expanded","true");
  const box=button.getBoundingClientRect();
  const left=Math.max(10,Math.min(box.left-15,innerWidth-tip.offsetWidth-12));
  const above=box.top-tip.offsetHeight-6;
  tip.style.left=left+"px";
  tip.style.top=(box.bottom+tip.offsetHeight+10<innerHeight ? box.bottom+5:Math.max(8,above))+"px";
}
function bindTips() {
  for (const button of document.querySelectorAll(".info")) {
    button.onpointerenter=e=>{if(e.pointerType==="mouse") showTip(button);};
    button.onpointerleave=()=>{if(document.activeElement!==button) closeTip();};
    button.onfocus=()=>{
      // Keep focused help clear of the frozen row label, including on reverse tab.
      const region=button.closest(".wide");
      if(region && !button.closest("th:first-child")) {
        const edge=region.querySelector("tbody th")?.getBoundingClientRect().right;
        const left=button.getBoundingClientRect().left;
        if(left<edge+4)region.scrollLeft-=edge+4-left;
      }
      showTip(button);
    };
    button.onblur=closeTip;
    let wasOpen=false;
    button.onpointerdown=()=>{wasOpen=currentTip===button && document.activeElement===button;};
    button.onclick=e=>{if(e.detail && wasOpen) closeTip(); else showTip(button);};
  }
}
document.addEventListener("pointerdown",e=>{if(!e.target.closest(".info")) closeTip();});
document.addEventListener("keydown",e=>{if(e.key==="Escape") closeTip();});
document.addEventListener("scroll",()=>{
  if(!currentTip)return;
  const rect=currentTip.getBoundingClientRect();
  const region=currentTip.closest(".wide");
  if(region && !currentTip.closest("th:first-child")) {
    const mid=rect.left+rect.width/2;
    if(mid<region.querySelector("tbody th")?.getBoundingClientRect().right || mid>region.getBoundingClientRect().right) {
      closeTip();
      return;
    }
  }
  if(document.activeElement===currentTip && rect.bottom>0 && rect.top<innerHeight && rect.right>0 && rect.left<innerWidth)showTip(currentTip);
  else closeTip();
},true);
window.addEventListener("resize",closeTip);

const pairLabels=["Legacy","Optimized"];
function bars(values,max,format,labels) {
  return values.map((v,i)=>`<div class="bar-row">
    <span class="${labels?"":"sr"}">${labels?labels[i]:i?"Treatment":"Reference"}</span>
    <div aria-hidden="true"><b style="width:${v==null?0:100*v/max}%"></b></div>
    <strong>${v==null?"Unavailable":format(v)}</strong></div>`).join("");
}
function change(value,unit,lower=false) {
  if (!Number.isFinite(value)) return "";
  const status=value===0?"":(lower?value<0:value>0)?"gain":"loss";
  return `<b class="${status}">${signed(value,1)}${unit}</b>`;
}
function metric(label,key,delta,chart) {
  return `<div class="metric"><div class="metric-title"><strong>${label}</strong>${key?info(key,label):""}${delta}</div>${chart}</div>`;
}
function dumbbell(a,b) {
  return `<div class="pair"><span>${fmt(a,1)}%</span>${paired(a,b)}<span>${fmt(b,1)}%</span></div>`;
}
function panel(title,description,body,extra="") {
  return `<section class="panel ${extra}"><h2>${title}</h2>${description?caption(description):""}${body}</section>`;
}
function disclosureRows(title, names, rows) {
  return disclosure("Data table",table(title,["Measure",...names],rows));
}
