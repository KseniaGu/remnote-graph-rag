const caseLink=(trial,turn,label=turn)=>jump("cases",label,state.bound?{evaluation:"compare",trial,turn}:{trial,turn});
const rowKey=r=>r.trial+":"+r.turn;
const caseNames={
  "local-explanation":"Attention and position", "local-comparison":"Encoder / decoder comparison",
  "true-local-miss":"RetNet explanation", "clarify-ambiguity":"EAGLE clarification",
  "direct-map":"Mamba map", "local-map-miss":"RetNet negative control", "stuck-quiz":"Scaling tutorial",
  "explain-to-map":"Explanation to map", "resolve-term":"Medusa follow-up",
  "normal-quiz":"Quiz practice","scope-refusal":"Out-of-scope request","topic-switch":"Topic change"
};
function turnLabel(turn) {
  const [task,n]=turn.split(".t");
  return caseNames[task]?caseNames[task]+(n?" · Turn "+n:""):turn;
}
const offset=v=>v==null?"Unavailable":v===0?"0 s":v<.001?"<1 ms":v<1?fmt(v*1000,2)+" ms":fmt(v,3)+" s";
function timeline(r,limit) {
  const stages=r.stages.filter(s=>s.start!=null && s.end!=null).sort((a,b)=>a.start-b.start);

  const delivery=`<div class="interval delivery-line"><span>Application${explain("Application timing","From submit. Time to first useful output · "+offset(r.first)+". Time to final outcome · "+offset(r.terminal)+".")}</span>
    <div aria-hidden="true">${r.terminal==null?"":`<i style="width:${100*r.terminal/limit}%"></i>`}
    ${r.first==null?"":`<b style="left:${100*r.first/limit}%"></b>`}</div>
    <strong>${seconds(r.terminal)}</strong></div>`;
  const spans=stages.map(s=>{
    const name=({search_knowledge_base:"Knowledge search",orchestrator:"Orchestrator",analyst:"Analyst",retriever:"Retriever",mentor:"Mentor"})[s.label]||pretty(s.label);
    const help=offset(s.start)+" to "+offset(s.end)+" from submit · "+offset(s.end-s.start)+" elapsed · "+pretty(s.outcome);
    return `<div class="interval"><span>${name}${explain(name,help)}</span>
      <div aria-hidden="true"><i style="left:${100*s.start/limit}%;width:${100*(s.end-s.start)/limit}%"></i></div>
      <strong>${esc(offset(s.end-s.start))}</strong></div>`;
  }).join("");
  const axis=`<div class="interval axis"><span>From submit</span><div>${[0,.5,1].map(x=>`<span>${fmt(x*limit,x?2:0)} s</span>`).join("")}</div><strong>Elapsed</strong></div>`;
  return `<h3>Execution timeline</h3><div class="time-key"><span>Application</span><span>Stage</span>${r.first==null?"":"<span>Time to first useful output</span>"}</div>
    ${axis}${delivery}${spans||caption("No stage intervals recorded.")}`+
    disclosure("Stage offsets",caption("Seconds from submit. Stages may overlap. A tick can represent a zero or subpixel interval.")+
      table("Seconds from submit",["Stage","Start","End","Outcome"],stages.map(s=>[pretty(s.label),fmt(s.start,6),fmt(s.end,6),pretty(s.outcome)])));
}
function retrievalDetail(x) {
  const fields=Object.entries(evidenceFields).filter(([k])=>x[k]!=null).map(([k,v])=>[term(v),x[k]]);
  if(x.relationship_context!=null)fields.push(["Relationship context",x.relationship_context?"Present":"Absent"]);
  if(x.graph_synthetic_edges!=null)fields.push(["Synthetic edges",x.graph_synthetic_edges]);
  return "<h3>Retrieval evidence</h3>"+caption(pretty(x.capture)+" capture · Retrieval quality not scored")+
    (fields.length?notes(fields):caption("No counts captured."))+
    disclosure("Retrieval trace events",caption("These counts describe recorded processing events. A single event may contain multiple results. "+methodLink("metrics","Trace definitions","retrieval-guide"))+
      caption("Recorded status · "+(x.outcome?pretty(x.outcome):unique(x.statuses.map(pretty)).join(", ")||"Unavailable"))+
      (Object.keys(x.stages).length?table("Trace events",["Stage","Events"],Object.entries(x.stages).map(([k,n])=>[term(eventGuide[k]),n])):caption("No trace events recorded.")));
}
function deliveryLabel(value) {
  return ({answer:"Text answer",graph:"Graph",no_results:"No results",limitation:"Limitation notice",error:"Error"})[value]||"Outcome unavailable";
}
function caseCard(group,row,limit) {
  if(!row)return panel(group.name,"Outside this plan","");
  if(row.state!=="Submitted")return panel(group.name,row.state==="Withheld"?"Skipped follow-up":"Unsubmitted",
    "<p>"+(row.stop==="no_matching_prior_delivery_branch"?"The previous outcome did not open the required branch.":pretty(row.stop))+
    "</p>"+caption("No reply, latency or score. The planned turn stays in coverage."));
  return panel(group.name,`${deliveryLabel(row.delivery)} · ${row.branch==="initial"?"Initial request":row.branch?"Follow-up":"Branch unavailable"}`,
    notes([["Benchmark verdict",pretty(row.verdict)],["Observed route",row.route.map(pretty).join(" → ")||"No worker recorded"],
      ["Time to first useful output",row.first==null?"No recorded event":seconds(row.first)],["Time to final outcome",seconds(row.terminal)],
      ...(row.failures.length?[["Failure signals",unique(row.failures.map(pretty)).join(" · ")]]:[])])+
    timeline(row,limit)+retrievalDetail(row.retrieval)+
    disclosure("Deterministic checks",caption("Individual checks include advisory signals and required judgments. Only gating checks determine the verdict. "+methodLink("metrics","Check definitions","status-guide"))+
      table("Checks by dimension",["Dimension",...statusHeaders()],
      Object.keys(row.checks).map(k=>[term(checkGuide[k]),...countsFor([row],k)])))+
    disclosure("Turn metadata",notes([["Turn ID",esc(row.turn)],["Delivery",esc(row.delivery??"Unavailable")],
      ["Origin",esc(row.origin??"Unavailable")],["Branch",esc(row.branch??"Unavailable")]])),"case-card");
}
function caseContext(r) {
  const note=reviewFor(r);
  const context=[];
  if(compared()){
    if(r.trial===2 && r.turn==="stuck-quiz.t3")context.push(["Recorded delay · Trial 2","The Analyst occupied 105.29 s. Useful output began 95.42 s into that stage. Delivery completed with zero retries. The trace cannot separate queueing, prefill, hidden reasoning or serving causes. The route also changed in Trial 1 and stayed with Mentor in Trial 3."]);
    const observations={
      "resolve-term":"The candidate selected no retrieval tool. Its local-only limitation respected scope but failed the task. Two follow-ups per trial required an answer first. The historical path had violated the initial scope.",
      "clarify-ambiguity":"The candidate requested clarification before using tools. The historical path exhausted sources. Neither notice triggered a useful event.",
      "local-comparison":"Both missed the requested comparison across all three trials. Candidate fallback exhausted the available fixture after a local topic mismatch.",
      "local-map-miss":"The negative control returned off-topic maps in both configurations. Linked edges can still miss the requested subject.",
      "direct-map":"Both configurations preserved the sourced Mamba family relation across trials."
    };
    if(Object.hasOwn(observations,r.task))context.push(["Comparison across trials",observations[r.task]]);
  }
  if(note) {
    context.push(["Qualitative assessment",esc(note.note.replace("Candidate branch withheld.","Candidate follow-up skipped."))+" "+(note.candidate_available?"":"Candidate reply unavailable.")]);
    if(note.accuracy)context.push(["Factual accuracy",esc(note.accuracy)]);
  }
  return panel("Case assessment",note?"Trial 1 · Provisional AI-assisted review"+info("supportReview","Assessment provenance")+" · "+note.dimensions.map(esc).join(" · "):
    "No qualitative assessment is available for this turn.",(context.length?notes(context):"")+
    (context.length?caption(note?"Source · Trial 1 paired assessment worksheet and saved application records.":"Source · Saved comparison and trial records. Execution measurements appear below."):""));
}
function caseView(groups) {
  const all=groups[0].rows;
  const indexes=groups.map(g=>new Map(g.rows.map(r=>[rowKey(r),r])));
  const at=r=>indexes.map(index=>index.get(rowKey(r)));
  const params=state.params;
  const filterOptions={
    task:[["","All tasks"],...taskList(groups[0]).map(t=>[t,caseNames[t]||t])],
    scope:[["","All trials"],...groups[0].trials.map(t=>[String(t.trial),"Trial "+t.trial])],
    status:[["","All outcomes"],["skipped","Skipped follow-ups"],["fail","Failed"],["unscorable","Unscorable"],["graph","Graphs"],["answer","Answers"]]
  };
  const filters=Object.fromEntries(Object.entries(filterOptions).map(([k,opts])=>[k,opts.find(([v])=>v===params.get(k))?.[0]||""]));
  const rows=all.filter(r=>(!filters.task||filters.task===r.task) && (!filters.scope||filters.scope===String(r.trial)) &&
    (!filters.status||at(r).some(x=>x && (filters.status==="skipped"?x.state==="Withheld":x.verdict===filters.status||x.delivery===filters.status))));
  const selected=rows.find(r=>rowKey(r)===params.get("trial")+":"+params.get("turn"));
  const r=selected||rows[0];
  const select=(key,title,options,value)=>`<label>${title}<select id="${key}">${options.map(([v,name])=>`<option value="${esc(v)}" ${v===value?"selected":""}>${esc(name)}</option>`).join("")}</select></label>`;
  const controls=`<div id="case-controls">${Object.entries(filterOptions).map(([k,v],i)=>select(k,["Task","Trial","Outcome"][i],v,filters[k])).join("")}
    ${select("turn","Matching turns ("+rows.length+")",rows.map(x=>[rowKey(x),"Trial "+x.trial+" · "+turnLabel(x.turn)]),r&&rowKey(r))}</div>`;
  const shortcuts=compared()?`<div class="shortcuts">${caseLink(2,"stuck-quiz.t3","Tutoring delay")}${jump("cases","Skipped follow-ups",{status:"skipped"})}${caseLink(1,"local-comparison.t1","Comparison")}${caseLink(1,"clarify-ambiguity.t1","Clarification")}${caseLink(1,"direct-map.t1","Positive map")}${caseLink(1,"local-map-miss.t1","Negative map")}</div>`:"";
  const head=heading(cohort(groups))+shortcuts+controls;
  if(!r)return head+panel("No matching turns","Try a different task, trial or outcome.",jump("cases","Clear filters"));
  const episode=all.filter(x=>x.trial===r.trial && x.task===r.task);
  const limit=Math.max(.001,...at(r).flatMap(x=>[x?.terminal??0,...(x?.stages||[]).map(s=>s.end??0)]));
  const tabs=episode.map(x=>{
    const title="Turn "+(episode.indexOf(x)+1)+" · "+at(x).map(y=>y?.state==="Withheld"?"Skipped":deliveryLabel(y?.delivery)).join(" / ");
    return x===r?`<strong aria-current="step">${esc(title)}</strong>`:jump("cases",title,{...filters,status:rows.includes(x)?filters.status:"",trial:x.trial,turn:x.turn});
  });
  const cards=at(r).map((x,i)=>caseCard(groups[i],x,limit));
  return head+(params.has("turn")&&!selected?caption("Linked turn unavailable in this selection. Showing the first match."):"")+
    `<h2 class="section-title">Trial ${r.trial} · ${esc(caseNames[r.task]||r.task)}</h2><div class="episode">${tabs.join("")}</div>`+
    stack(caseContext(r),cards.length===2?grid(...cards):cards[0]);
}
function bindCases() {
  $("case-controls").onchange=e=>{
    const params={task:$("task").value,scope:$("scope").value,status:$("status").value};
    if(e.target.id==="turn")[params.trial,params.turn]=e.target.value.split(":");
    history.pushState(null,"",link("cases",params));
    state.params=new URLSearchParams(params);
    render();
    $(e.target.id).focus({preventScroll:true});
    $("message").textContent=$("turn").selectedOptions[0]?.textContent||"No matching turns";
  };
}
