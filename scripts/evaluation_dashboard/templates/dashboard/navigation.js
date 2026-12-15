function menu(open) {
  $("navigation").classList.toggle("open",open);
  $("menu").setAttribute("aria-expanded",String(open));
}
$("menu").onclick = ()=>menu(!$("navigation").classList.contains("open"));
document.addEventListener("keydown",e=>{
  if (e.key==="Escape" && $("navigation").classList.contains("open")) {
    menu(false);
    $("menu").focus();
  }
});
// A scoped review is independent of the saved evaluation carried by the sidebar.
const reviewPages={
  semantic:comparison=>comparison?.worksheet.length>0,
  assessment:comparison=>Boolean(comparison?.assessment)
};
function selectedGroups(keyOfView=state.evaluation) {
  const comparing = keyOfView==="compare";
  const groups = comparing ? review.groups.map(i=>data.groups[i]) : [empirical.find(g=>g.key===keyOfView)];
  const key = r => r.trial+":"+r.turn;
  const flatten = g=>g.trials.flatMap(t=>t.rows.map(r=>({...r,trial:t.trial})));
  // The candidate's registered plan includes withheld branches and excludes unoffered turns.
  const offered = comparing ? new Set(flatten(groups[1]).map(key)) : null;
  return groups.map((g,i)=>{
    const rows = flatten(g).filter(r=>!offered || offered.has(key(r)));
    const submits = rows.filter(r=>r.state==="Submitted");
    return {key:g.key,label:esc(g.label),name:comparing?armNames[i]:esc(g.title),trials:g.trials,
      population:g.trials[0].population,rows,submits,first:submits.filter(r=>r.first!=null).length};
  });
}

const empirical=data.groups.filter(g=>g.trials[0].population==="Empirical application");

const boundArms=review?review.groups.map(i=>data.groups[i]):[];
for (const g of empirical) {
  g.date=g.trials.map(t=>t.date).sort().at(-1);
  g.key=g.trials.map(t=>t.identity+"-"+t.trial).join(".");
  g.title=g===boundArms[0]?"Historical reference":g===boundArms[1]?"Mixed-provider configuration":g.label.replace(/^WP\w+\s+/,"");
}
empirical.sort((a,b)=>b.date.localeCompare(a.date));
const latest=empirical[0];
const armNames=["Historical",review && boundArms[1]===latest?"Latest":"Mixed-provider configuration"];
const defaultKey=review && boundArms.includes(latest)?"compare":latest?.key;
let state;
function link(page, options={}) {
  const params=new URLSearchParams(state.evaluation?{evaluation:state.evaluation,...options}:options);
  return `#${page}?${params}`;
}
function nav() {
  const item=(page,label,symbol)=>`<a href="${link(page)}" ${page===state.page?'aria-current="page"':""}>${symbol?icon(symbol):""}${label}</a>`;
  const children=views=>Object.keys(views).map(key=>item(key,({
    performance:"Performance & Resources",semantic:"Semantic Evaluation",context:"Context & Grounding"
  })[key]||esc(pages[key]))).join("");
  const closed=new Set([...document.querySelectorAll("nav details:not([open])")].map(d=>d.dataset.group));
  const section=(symbol,label,views)=>`<details data-group="${symbol}" ${!closed.has(symbol)||Object.hasOwn(views,state.page)?"open":""}><summary>${icon(symbol)}${label}${icon("right")}</summary>${children(views)}</details>`;
  const scrollTop=$("navigation").parentElement.scrollTop;
  $("navigation").innerHTML=`${item("overview","Overview","overview")}
    <div class="nav-sections">
      ${section("studies","Component studies",componentPages)}
      ${section("evaluation","Application evaluation",applicationPages)}
    </div>
    ${item("methods","Methodology","book")}
    ${item("history","Evaluation history","history")}`;
  if (innerWidth>1000) {
    $("navigation").parentElement.scrollTop=scrollTop;
    $("navigation").querySelector("[aria-current]").scrollIntoView({block:"nearest"});
  }
}
function selection() {
  const root=$("selection");
  root.hidden=!Object.hasOwn(applicationPages,state.page)||!latest;
  if(root.hidden) {root.replaceChildren();return;}
  if(Object.hasOwn(reviewPages,state.page)) {
    root.hidden=!state.bound;
    root.innerHTML=state.bound?'<strong>Historical reference vs mixed-provider configuration</strong>':"";
    return;
  }
  const selected=empirical.find(g=>g.key===state.evaluation);
  const comparing=state.evaluation==="compare";
  const option=g=>`<option value="${g.key}">${esc(g.title)} · ${g.date}</option>`;
  root.innerHTML=`<select aria-label="Application evaluation" id="evaluation">
    ${comparing?'<option value="compare">Historical vs '+armNames[1].toLowerCase()+'</option>':""}
    <optgroup label="Latest Evaluation">${option(latest)}</optgroup>
    ${empirical.length>1?`<optgroup label="Historical Evaluations">${empirical.slice(1).map(option).join("")}</optgroup>`:""}
    </select>
    ${comparing?`<a href="${link(state.page,{evaluation:boundArms[1].key})}">View ${armNames[1].toLowerCase()}</a>`:
      review && boundArms.includes(selected)?`<a href="${link(state.page,{evaluation:"compare"})}">Compare with ${selected===boundArms[0]?armNames[1].toLowerCase():"reference"}</a>`:""}`;
  $("evaluation").value=state.evaluation;
  $("evaluation").onchange=e=>{location.hash=link(state.page,{evaluation:e.target.value});};
}
function render() {
  const {page}=state;
  closeTip();
  if ($("plot")?.data) Plotly.purge($("plot"));
  selection();
  const application=Object.hasOwn(applicationPages,page);
  $("location").textContent=application?"Application evaluation":Object.hasOwn(componentPages,page)?"Component optimization experiments":"Evaluation program";
  nav();
  document.title=pages[page]+" · RemNote Graph RAG";
  const groups=latest?selectedGroups(state.bound?"compare":state.evaluation):[];
  const views={overview,retrieval:ranking,context:contextView,workflow,graphs,models,prompts,
    configuration,deterministic,semantic,evidence,performance:performanceView,cases:caseView,assessment,methods,history:historyView};
  $("content").innerHTML=application && !groups.length?heading("No empirical evaluations included. See Evaluation History for diagnostic records."):views[page](groups);
  if (state.bound && state.evaluation!=="compare") {
    $("content").querySelector("h1").insertAdjacentHTML("afterend",caption("Showing the only reviewed comparison. Your saved evaluation remains selected on other pages."));
  }
  if (state.missing && application) {
    const notice=document.createElement("p");
    notice.className="result";
    notice.textContent="The linked evaluation is absent from this edition. Check Evaluation History for included runs.";
    $("content").prepend(notice);
  }
  if (page==="retrieval") bindRanking();
  if ($("case-controls")) bindCases();
  if ($("analysis")) distribution(groups);
  bindTips();
}
function route() {
  const [page,query]=location.hash.slice(1).split("?");
  const params=new URLSearchParams(query);
  const key=params.get("evaluation");
  // A stale link must never silently acquire the bound comparison's judgments.
  const available=(review && key==="compare") || empirical.some(g=>g.key===key);
  const evaluation=key==null?defaultKey:available?key:latest?.key;
  const matched=evaluation==="compare" && params.get("population")!=="submitted";
  const clock=Number(params.get("clock"));
  state={params,bound:Object.hasOwn(reviewPages,page) && reviewPages[page](review),page:Object.hasOwn(pages,page)?page:"overview",evaluation,missing:key!=null && evaluation!==key,
    population:matched?"paired":"submitted",focus:params.get("range")==="focus",
    clock:matched && Number.isInteger(clock) && review.clocks[clock]?clock:clock===3?3:0};
  render();
  window.scrollTo(0,0);
  if(state.page==="methods" && ["status-guide","retrieval-guide","measurement-guide","rubrics"].includes(params.get("section"))) {
    const target=$(params.get("section"));
    if(target) {
      target.scrollIntoView({block:"start"});
      target.focus({preventScroll:true});
      return;
    }
  }
  if (location.hash) {
    $("content").focus({preventScroll:true});
    $("message").textContent=pages[state.page]+" · "+($("evaluation")?.selectedOptions[0]?.textContent??"");
  }
}
$("navigation").onclick=e=>{if(e.target.closest("a")) menu(false);};
document.querySelector(".skip").onclick=e=>{e.preventDefault();$("content").focus();};
window.addEventListener("hashchange",route);
route();

