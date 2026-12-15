const pretty = x=>x==null?"Unavailable":esc(String(x).replaceAll("_"," "));
const unique = rows=>[...new Set(rows)];
const compared = ()=>state.bound||state.evaluation==="compare";
const cohort = groups=>groups.map(g=>`${g.name} · ${g.submits.length}/${g.rows.length} submitted`).join(" &nbsp; / &nbsp; ");
const taskList = g=>unique(g.rows.map(r=>r.task));
const worksheet = ()=>compared()?review.worksheet:[];
const reviewFor = r=>r.trial===1?worksheet().find(note=>note.turn===r.turn):null;

function configurationMatrix(groups) {
  const roles=unique(groups.flatMap(g=>g.trials.flatMap(t=>t.config.roles.map(r=>r.role))));
  const cell=(g,get)=>{
    const values=g.trials.map(t=>get(t.config));
    return unique(values).length===1?values[0]:values.map((v,i)=>`Trial ${g.trials[i].trial} · ${v}`).join("<br>");
  };
  const rows=roles.map(role=>[pretty(role),...groups.map(g=>cell(g,c=>{
    const r=c.roles.find(x=>x.role===role);
    return r?`${({"openai/gpt-oss-20b":"GPT-OSS 20B","nvidia/nemotron-3.5-super-vl:free":"Nemotron 3.5 Super VL"})[r.model]||pretty(r.model)}<br><small>${({groq:"Groq",openrouter:"OpenRouter",ollama:"Ollama"})[r.provider]||pretty(r.provider)} · ${pretty(r.prompt)}${role.startsWith("researcher")?" client":""}</small>`:"Unavailable";
  }))]);
  const fields=["analyst_retrieval","visualizer_retrieval","reranker","storage","cache","concurrency"];
  const settings=groups.flatMap(g=>g.trials.flatMap(t=>t.config.roles.map(r=>[
    g.name+" · "+t.trial,pretty(r.role),pretty(r.max_tokens),pretty(r.temperature),pretty(r.top_p),pretty(r.timeout),pretty(r.reasoning)])));
  const observed=groups.flatMap(g=>g.trials.flatMap(t=>t.serving.map(s=>[g.name+" · "+t.trial,pretty(s.provider),pretty(s.model),s.attempts])));
  const matrix=[...rows,...fields.map(k=>[pretty(k),...groups.map(g=>cell(g,c=>pretty(c[k])))])];
  const changed=matrix.filter(([,a,b])=>groups.length===2 && a!==b);
  const settingsTable=values=>'<div class="settings">'+table("Effective configuration",["Role or control",...groups.map(g=>g.name)],values)+'</div>';
  return panel("Effective settings","Configured provider, model and prompt version",
    (changed.length?'<div class="changed">'+settingsTable(changed)+'</div>'+disclosure("Unchanged settings",settingsTable(matrix.filter(r=>!changed.includes(r)))):settingsTable(matrix))+
    caption("Orchestrator versions cover routing and graph indexing. "+(groups.every(g=>boundArms.some(b=>b.key===g.key))?
    "Researcher v1 is nested client metadata. The workflow loaded v6.":"Researcher client versions alone do not establish the loaded workflow prompt."))+
    disclosure("Observed serving identities",observed.length?table("Recorded serving",["Configuration · trial","Provider","Model","Attempts"],observed)+
      caption("Counts use recorded serving labels and verified Groq receipts. Missing or unrecognized labels stay unavailable."):"No serving identity recorded.")+
    disclosure("Generation controls",table("Generation settings",["Configuration · trial","Role","Token cap","Temperature","Top p","Timeout (s)","Reasoning"],settings)));
}

function configuration(groups) {
  const plan=groups.map(g=>panel(g.name,`${taskList(g).length} tasks · ${g.trials.length} trial${g.trials.length===1?"":"s"}`,
    `<div class="numbers plan"><div>Planned<strong>${g.rows.length}</strong></div><div>Submitted<strong>${g.submits.length}</strong></div><div>Useful<strong>${g.first}</strong></div></div>`+
    caption(unique(g.trials.map(t=>t.boundary==="reflex_application"?"Application-level measurement"+info("application","Application-level measurement"):pretty(t.boundary))).join(" · "))));
  return heading(compared()?"The comparison uses 45 planned turns per configuration. The full historical baseline includes 60 submissions.":"The registered plan includes conditional follow-ups, even when the preceding reply prevented submission.")+
    stack(groups.length===2?grid(...plan):plan[0],configurationMatrix(groups),
      panel("Benchmark coverage","Planned turns per task across selected trials",
        table("Offered tasks",["Task",...groups.map(g=>g.name)],taskList(groups[0]).map(task=>[
          jump("cases",caseNames[task]||task,{task}),...groups.map(g=>g.rows.filter(r=>r.task===task).length)]))+
        caption("The frozen suite tests explanations, maps, permissions and tutoring episodes. "+jump("methods","How eligibility works"))));
}

function taskResults(g) {
  return taskList(g).map(task=>{
    const results=g.trials.map(t=>t.tasks[task]);
    const eligible=results.length===3 && results.every(x=>["fail","pass"].includes(x));
    return {task,results,eligible,passed:eligible && results.every(x=>x==="pass")};
  });
}
function composition(labels,values) {
  const total=values.reduce((a,b)=>a+b,0);
  if(!total)return caption("No observations.");
  return `<div class="composition" aria-hidden="true">${values.map((v,i)=>`<i class="part${i}" style="width:${100*v/total}%"></i>`).join("")}</div>
    <div class="key">${labels.map((label,i)=>`<span><i class="part${i}"></i>${label} <b>${values[i]}</b></span>`).join("")}</div>`;
}

const comparisonJump=(page,text,params={})=>jump(page,text,{evaluation:"compare",...params});
function assessment(groups) {
  if(!state.bound)return heading("No reviewed deployment comparison is included in this edition.");
  const [useful,text]=review.clocks;
  return heading("Retain the production configuration. The mixed-provider package improved typical latency but delivered fewer outputs and worsened the text-answer tail.")+
    stack(grid(panel("Responsiveness · Met","30 pairs with matching useful output type · Time to first useful output",
      legend(...armNames,"bars")+timeBars("P50","useful",[useful.reference.median,useful.candidate.median],15)+
      `<p>Paired change (P50) ${info("paired","Paired change")} <strong>${signed(useful.delta.median)} s</strong>. ${useful.faster} pairs improved, including all six positive maps.</p>`+
      comparisonJump("performance","Inspect matched times")),
    panel("Delivery · Missed",deliveryNote,
      metric("Useful delivery","delivery","",bars(groups.map(g=>g.first),45,n=>n+"/45",armNames))+
      "<p>Six skipped follow-ups and fewer submissions with output reduced coverage. Both configurations missed the requested encoder/decoder comparison.</p>"+caseLink(1,"local-comparison.t1","Inspect unanswered comparison"))),
    panel("Stability and continuity · Missed","This comparison describes complete application configurations. Individual model and provider effects cannot be isolated.",
      notes([[comparisonJump("performance","Text-answer tail",{clock:1}),`P90 rose from ${seconds(text.reference.p90)} to ${seconds(text.candidate.p90)} across 21 matched answers, even as pooled P90 improved.`],
        [caseLink(2,"stuck-quiz.t3","Tutoring delay"),"Time to first useful output peaked at 98.36 s. The largest delay fell inside the Analyst stage on a changed route."],
        [caseLink(1,"resolve-term.t2","Lost continuity"),"The prior Medusa limitation prevented two follow-ups in every candidate trial."],
        [caseLink(1,"clarify-ambiguity.t1","Clarification"),"EAGLE clarification improved in all three trials. This safeguard is independent of the package decision."]])+
      caption("Production latency remains unestablished. "+comparisonJump("configuration","Compare configurations")+" · "+methodLink("design","Comparison eligibility"))));
}

const checkGuide={
  routing:["Routing","Required and forbidden workers, sequence and loop detection. Some sequence diagnostics are advisory."],
  scope:["Request scope","Whether the request was classified within the allowed scope. Source permissions are also checked through tool rules."],
  tools:["Tool use","Required and forbidden tools, qualified arguments, limits per worker and evidence from permitted web calls."],
  delivery:["Delivery","Required response format, delivery errors and retrieval failure notices. A delivered limitation may still fail."],
  graph:["Graph structure","Presence, node and edge bounds, and dangling edges. Passing these checks does not establish relevance or factual correctness."],
  retrieval:["Retrieval","Lookup order, status, outcome, local lookup completion and evidence gaps where assessed."],
  fallback:["Fallback","Whether source exhaustion matched the expected fallback outcome."],
  budget:["Resource limits","Limits on worker steps, model calls, attempts, retries, searches, tokens and latency."],
  termination:["Termination","Whether the workflow reached a required stopping point."],
  reliability:["Reliability","Forbidden failures and diagnostic signals such as truncated model output."],
  efficiency:["Optional lookup","Whether an optional local lookup was justified. Depends on available evidence."],
  recovery:["Recovery","Whether a required next step was offered after a limitation."],
  must_have:["Required content","Scenario-specific essentials such as a teaching move, graph anchor or required directed edge. Some need semantic review."],
  critical_error:["Critical errors","Checks that prohibited mistakes are absent. A pass means the safeguard was satisfied."],
  grounding:["Grounding","Support for claims or graph relations in allowed evidence. May need reviewed evidence unavailable to automated checks."],
  modality:["Response format","Whether the response used the requested medium."],
  continuity:["Continuity","Whether the reply carries forward the relevant conversational context."]
};
const checkStatuses={
  pass:["Pass","The recorded check met its criterion."],
  fail:["Fail","The check failed, including verified absences when required by the scenario."],
  not_observed:["Not observed","The check could not be decided from the evidence or an eligible semantic judgment was missing."],
  not_applicable:["Not applicable","The check is explicitly marked outside the applicable requirements. Omitted checks are not counted."]
};
const term=([label,help])=>`<span class="term">${label}${explain(label,help)}</span>`;
const statusHeaders=()=>Object.values(checkStatuses).map(term);
const countsFor=(rows,k)=>Object.keys(checkStatuses).map(key=>rows.reduce((n,r)=>n+(r.checks[k]?.[key]??0),0));
function checkRate([passes,failures],name) {
  const n=passes+failures;
  if(!n)return `<div class="unassessed">${name} · Not assessed</div>`;
  const percent=100*passes/n;
  return `<div class="check-rate"><span aria-hidden="true"><i style="width:${percent}%"></i></span><b><span class="sr">${name} </span>${fmt(percent,1)}%</b><span>${passes}/${n}</span></div>`;
}
function dimensionPanel(groups) {
  const keys=Object.keys(checkGuide).filter(k=>groups.some(g=>g.submits.some(r=>r.checks[k])));
  const dataRows=keys.map(k=>[k,groups.map(g=>countsFor(g.submits,k))]);
  const rows=dataRows.map(([k,values])=>{
    const rates=values.every(([p,f])=>!p&&!f)?'<div class="unassessed">Not assessed</div>':
      values.map((counts,i)=>checkRate(counts,groups[i].name)).join("");
    return `<div class="check-row"><strong>${term(checkGuide[k])}</strong><div>${rates}</div></div>`;
  }).join("");
  const details=dataRows.flatMap(([k,values])=>values.map((counts,i)=>[checkGuide[k][0],groups[i].name,...counts]));
  return panel("Deterministic checks by dimension"+info("checks","Deterministic checks"),
    "Passes / assessed checks · Includes advisory checks",
    caption("Execution checks use recorded behavior. Requirements awaiting semantic judgment remain unobserved and do not count as failures.")+
    (groups.length===2?legend(...armNames,"bars"):caption(groups[0].name))+rows+
    caption("Rates exclude missing and inapplicable checks. Graph structure can pass even when a map is off topic. "+methodLink("metrics","Scoring rules","status-guide"))+
    disclosure("Assessment counts",table("All recorded check outcomes",["Dimension","Configuration",...statusHeaders()],details)));
}
function taskMatrix(groups) {
  const headers=["Task",...groups.flatMap(g=>g.trials.map(t=>
    `<span class="trial-group">${g.name}</span>Trial ${t.trial}`))];
  const labels=groups.map(g=>[g.name,g.trials.length]);
  const rows=taskList(groups[0]).map(task=>[
    jump("cases",caseNames[task]||task,{task}),
    ...groups.flatMap(g=>g.trials.map(t=>{
      const value=t.tasks[task];
      return `<span class="tile verdict-${value}">${pretty(value)}</span>`;
    }))
  ]);
  return disclosure("Whole-task verdicts by trial",caption("A failed turn fails the task. An unscorable trial prevents pass³ confirmation.")+
    '<div class="verdicts">'+table("Whole tasks by trial",headers,rows,labels)+'</div>');
}
function deterministic(groups) {
  const panels=groups.map(g=>{
    const tasks=taskResults(g);
    const scored=tasks.filter(t=>t.eligible).length;
    const passed=tasks.filter(t=>t.passed).length;
    const counts=["pass","fail","unscorable","missing"].map(k=>g.submits.filter(r=>(r.verdict??"missing")===k).length);
    return panel(g.name+info("repeated","Pass³"),"Whole tasks · Three eligible trials",
      `<div class="numbers"><div>Confirmed pass³<strong>${scored?passed:"Not scored"}</strong></div><div>Fully scorable<strong>${g.trials.length===3?scored+"/"+tasks.length:"Ineligible"}</strong></div></div>`+
      caption("Benchmark verdict · "+g.submits.length+" submitted turns of "+g.rows.length+" planned")+
      composition(["Passed","Failed","Unscorable","Missing"],counts));
  });
  const outcomes=unique(groups.flatMap(g=>g.submits.map(r=>r.delivery)));
  return heading("Pass³ requires a whole task to pass in all three trials. A failed requirement overrides missing judgments. Otherwise, a missing required judgment leaves the turn unscorable.")+
    stack(groups.length===2?grid(...panels):panels[0],taskMatrix(groups),dimensionPanel(groups),
      panel("Delivery outcomes","A delivered reply can still fail the benchmark.",
        table("Delivery classes",["Outcome",...groups.map(g=>g.name)],[
          ...outcomes.map(d=>[pretty(d),...groups.map(g=>g.submits.filter(r=>r.delivery===d).length)]),
          ["Skipped follow-ups",...groups.map(g=>g.rows.filter(r=>r.state==="Withheld").length)],
          ["Other unsubmitted",...groups.map(g=>g.rows.filter(r=>r.state==="Unsubmitted").length)]
        ])+jump("cases","Inspect turn outcomes")));
}

const dimensions={
  "Completeness":"Does the answer address the required concepts, including essential qualifications?",
  "Faithfulness":"Are claims supported by the evidence admitted to this response? A supported claim can still be factually wrong.",
  "Relevance":"Does the reply address the learner’s current request in its conversational context?",
  "Context continuity":"Does the response preserve the relevant antecedent, topic and learner state across turns?",
  "Pedagogy":"Does the teaching move help at this point, for example by giving an appropriate hint?",
  "Graph semantic quality":"Do the focal entities, directed relations and supporting sources answer the requested question?"
};
function semantic() {
  if(!state.bound)return heading("No application worksheet is bound to this edition. Historical diagnostic results are available below.")+pilot();
  const rows=review.worksheet;
  const observed=rows.filter(x=>x.candidate_available);
  const coverage=Object.entries(dimensions).map(([key,desc])=>{
    const total=rows.filter(x=>x.dimensions.includes(key)).length;
    const n=observed.filter(x=>x.dimensions.includes(key)).length;
    return `<div class="availability"><span>${term([key,desc])}</span><div aria-hidden="true">${Array.from({length:total},(_,i)=>`<i class="${i<n?"recorded":""}"></i>`).join("")}</div><b>${n}/${total}</b></div>`;
  }).join("");
  const findings=[
    ["Factual accuracy","local-explanation.t1","Both confused invariance with equivariance. The candidate also overgeneralized rotary position guidance."],
    ["Tutoring continuity","stuck-quiz.t3","After a contextual hint, the candidate shifted away from the learner’s difficulty with scaling."],
    ["Graph grounding","local-map-miss.t1","Positive maps retained the directed Mamba relation. Both RetNet controls linked sources to unrelated topics."]
  ];
  return heading("Trial 1 · "+observed.length+" observed pairs across "+rows.length+" scoped rows. The qualitative comparison has no automated quality scores.")+
    stack(grid(panel("Response quality"+info("supportReview","Review method"),"Masked, AI-assisted review · Provisional",
      notes(findings.map(([label,turn,text])=>[caseLink(1,turn,label),text]))+caption("Accuracy concerns factual correctness. Faithfulness concerns support in admitted evidence.")),
    panel("Semantic assessment coverage","Trial 1 · Available pairs / scoped rows per criterion",coverage+
      caption("Counts show availability only. A response may contribute to multiple criteria. "+methodLink("metrics","Criterion definitions","rubrics")))),
    panel("Reviewed responses","Two Medusa follow-ups have a historical reply only.",
      disclosure("Assessment method",caption(definitions.supportReview+" No evaluator model or grading framework is specified for this worksheet. Route and style could reveal the configuration."))+
      `<div class="responses">${rows.map(x=>`<article><div>${caseLink(1,x.turn,turnLabel(x.turn))}<small>${x.candidate_available?"Observed pair":"Candidate unavailable"}</small></div>
      <div>${esc(x.note.replace("Candidate branch withheld.","Candidate follow-up skipped."))}${x.accuracy?`<p><strong>Factual accuracy</strong> · ${esc(x.accuracy)}</p>`:""}<small>${x.dimensions.map(esc).join(" · ")}</small></div></article>`).join("")}</div>`),
    pilot(),methodLink("evaluators","Evaluator selection and calibration"));
}
function pilot() {
  return panel("Historical semantic pilot","Ten saved rows · Qwen 3.8 27B via OpenRouter and DeepInfra FP8 · Diagnostic only",
    `<div class="pilot">${composition(["Valid score format","Invalid","Not scored"],[7,1,2])}</div>`+
    caption("Format checks establish whether a score could be recorded. Judgment quality remains unvalidated. The judge returned unusable one-character reasons for all four numerical G-Eval rows. These results carry no weight in the application comparison.")+
    disclosure("Historical judge results",table("Diagnostic pilot",["Criterion","Scenario","Raw result","Interpretation"],[
      ["Completeness","Attention","Invalid","Required judgment omitted"],
      ["Completeness","RetNet","0 normalized","Review disputed this failure"],
      ["Faithfulness","Attention","Not scored","Verification exceeded the limit"],
      ["Faithfulness","ColBERT","Not scored","Only 7 of 21 claims assessable"],
      ["Relevance","Attention","10/10","Diagnostic"],
      ["Relevance","EAGLE","0/10","Combined review gave 5/10"],
      ["Continuity","Topic switch","Scored","Categorical judgment"],
      ["Continuity","Medusa","Scored","Categorical judgment"],
      ["Pedagogy","Scaling hint","10/10","Diagnostic"],
      ["Graph quality","Mamba","1/10","Combined review gave 4/10"]])+
      caption("DeepEval 4.3.6 G-Eval used fixed steps for relevance, pedagogy and graph quality. Separate categorical methods assessed essential facts and continuity. Faithfulness required span extraction and claim verification. The prior combined review is a diagnostic reference with incomplete independent validation.")));
}

const evidenceFields={
  queries:["Retrieval queries","Distinct invocation and query-ordinal pairs in detailed retrieval events."],
  selected_at_cutoff:["Results retained after cutoff","Sum of retained positions across recorded legacy cutoff events. The same result can recur."],
  local_results:["Local retrieval results","Local result count recorded by the application observation, when available."],
  bounded_evidence:["Bounded evidence items","Items in the captured runtime evidence list after bounds. Admission to a reply is separate."],
  admitted_sources:["Admitted sources","Source entries in the saved response evidence."],
  admitted_concepts:["Admitted concepts","Concept identifiers in the saved response evidence."],
  graph_sourced_edges:["Source-linked graph edges","Edges carrying at least one source reference. Synthetic edges may also have references."],
  graph_edges:["Total graph edges","All edges in the delivered graph artifact, including synthetic associations."]
};
const eventGuide={
  route:["Routing","Retrieval route decisions."],query:["Query","Query events. Distinct queries use the invocation and query ordinal."],
  vector_response:["Vector response","Recorded responses from vector search."],topic_check:["Topic check","Checks for topic fit."],
  legacy_after_cutoff:["After cutoff","Snapshots of results retained by the legacy cutoff."],
  legacy_score_filter:["Score filter","Legacy score filtering events."],visualizer_anchors:["Map anchors","Graph anchor selection events."],
  context_cap:["Context limit","Events applying context bounds."]
};
const absenceGuide="0 is a recorded zero. A dash marks an unrecorded value. N/A means not applicable. Not scored means no eligible score. Skipped turns were never submitted.";
function evidence(groups) {
  const keys=Object.keys(evidenceFields);
  const capturePanel=g=>panel(g.name,"Recording coverage · Field recorded / "+g.submits.length+" submitted turns",
    keys.map(key=>{
      const n=g.submits.filter(r=>r.retrieval[key]!=null).length;
      return `<div class="coverage telemetry"><span>${term(evidenceFields[key])}</span><div class="fill"><b style="width:${g.submits.length?100*n/g.submits.length:0}%"></b></div><b>${n}/${g.submits.length}</b></div>`;
    }).join("")+
    disclosure("Recorded observations",caption(absenceGuide+" Only submissions appear below.")+
      table("Retrieval observations",["Task and turn",...Object.values(evidenceFields).map(term)],
        g.submits.map(r=>[caseLink(r.trial,r.turn,caseNames[r.task]||r.task)+`<small class="turn-number">Trial ${r.trial} · Turn ${esc(r.turn.split(".t")[1]||r.turn)}</small>`,...keys.map(k=>r.retrieval[k]??"—")]))));
  return heading("Recording coverage counts submissions with a recorded field, including measured zeros. It does not measure retrieval success.")+
    stack(panel("How evidence reaches a response","Different stages use different units. The counts below are independent.",
      '<div class="flow">'+[["Retrieval","Queries and selected results"],["Context construction","Bounded items and clipping"],["Evidence admission","Sources and concepts retained"],["Grounding assessment","Support for claims and relations"]].map(([a,b])=>`<div><strong>${a}</strong><small>${b}</small></div>`).join("")+'</div>'+
      caption("Application ranking quality · Not scored. "+jump("retrieval","Prepared retrieval benchmark")+" · "+methodLink("metrics","Field definitions","retrieval-guide"))),
      groups.length===2?grid(...groups.map(capturePanel)):capturePanel(groups[0]),
      caption(worksheet().length?"The "+jump("semantic","Trial 1 review")+" found source-linked edges in both "+caseLink(1,"local-map-miss.t1","RetNet controls")+" despite the topic mismatch.":"No support assessment is bound to this selection. Source links establish attribution for individual edges only."));
}
