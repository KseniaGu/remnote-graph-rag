const methodPages={design:"Evaluation Design",metrics:"Metrics & Measurement",evaluators:"Evaluator Assessment"};
const methodLink=(topic,title,section)=>jump("methods",title,section?{topic,section}:{topic});
function methods() {
  const topic=Object.hasOwn(methodPages,state.params.get("topic"))?state.params.get("topic"):"design";
  const tabs=Object.entries(methodPages).map(([id,title])=>`<a href="${esc(link("methods",{topic:id}))}" ${id===topic?'aria-current="page"':""}>${title}</a>`).join("");
  return `<h1>Methodology</h1><div class="method-tabs" role="navigation" aria-label="Methodology topics">${tabs}</div>`+
    ({design:evaluationDesign,metrics:measurementGuide,evaluators:evaluatorAssessment})[topic]();
}
function evaluationDesign() {
  return stack(grid(panel("Evaluation levels","How well does the assistant find, use and explain evidence?",
    notes([["Components","Control inputs to isolate ranking, context, graph focus, routing and model-client behavior. These results apply at their own measurement boundaries."],
      ["Application","Follow complete scenarios through routing, tool use and delivery. The frozen benchmark covers explanations, topic changes, permissions, tutoring and maps."],
      ["Judgment","Combine execution checks with separately reviewed semantic evidence. "+methodLink("evaluators","Evaluator selection and calibration")]])),
    panel("Comparison eligibility","Historical vs mixed-provider configuration · Three trials per configuration",
      [["Structurally comparable turns",39],["Matching outcome",32],["Matching useful output type",30]].map(([k,n])=>
        `<div class="coverage"><span>${k}</span><div class="fill"><b style="width:${100*n/45}%"></b></div><b>${n}/45</b></div>`).join("")+
      "<p>Six skipped follow-ups have no paired time. Seven changed outcomes still have final times. Two matching notices have no useful event. The 30 useful pairs include 21 answers and nine graphs.</p>")),
    panel("Which observations count?","",
      notes([["Planned","The historical evaluation submitted 60 turns. The shared plan covers nine tasks and 15 turns per trial. A conditional follow-up stays in the plan when the required prior reply is absent."],
        ["Submitted","Each configuration contributes its own recorded events. Time to first useful output excludes notices. Time to final outcome includes them."],
        ["Matched","Match trial ordinal, turn, branch, resolved prompt, history depth and role order, summary presence, delivery origin, retrieval capture and timing boundary. Verify the same-session chain. Earlier generated replies and retrieved evidence may differ."],
        ["Interpretation","Compute paired changes before taking the median. These results describe complete configurations. Multiple changes prevent isolating model or provider effects."],
        ["Formal eligibility","The registered V2 protocol requires compatible serving evidence policies, the same role set and matching configured serving identities for each role. The Orchestrator and Retriever routes changed here, so formal V2 differences are withheld."]])),
    panel("Benchmark verdicts","A single check, a turn and a task have different denominators.",
      notes([["Turn","Any failed required check fails the turn. Otherwise, an unobserved required check leaves it unscorable. All required checks must pass. Advisory signals do not decide the verdict."],
        ["Whole task","Any failed turn fails the task. No completed turns means missing. An incomplete sequence without a failure is partial. A complete sequence with an unscorable turn is unscorable. Only all passes earn a pass."],
        ["Pass³","The same whole task must pass three eligible trials. Fully scorable coverage requires a pass or fail in each. The confirmed count is specific to that repeated benchmark."],
        ["Semantic gaps","Generated responses cannot receive scripted semantic credit. A later qualitative reading does not change the recorded benchmark verdict. "+methodLink("metrics","Check definitions","status-guide")]])));
}
function measurementGuide() {
  const target=(id,content)=>`<div id="${id}" tabindex="-1">${content}</div>`;
  return stack(target("measurement-guide",panel("Latency & resource usage","Timing starts and stops at different boundaries.",
    notes([["Application",definitions.application+" The first useful event requires content or a graph. The final outcome includes notices."],
      ["Workflow","Worker and tool spans can overlap. Their durations do not sum to application time. Formatter and retrieval studies measure component calls."],
      ["Model client",definitions.client+" Token-level time to first token, inter-token latency, time per output token, throughput and engine timings are unavailable."],
      ["Percentiles",definitions.median+" "+definitions.p90+" Use sorted rank ⌈0.9 × n⌉. Maximum is the longest recorded eligible duration."],
      ["Resources",definitions.tokens+" Attempt coverage includes retries. Tariff estimates are separate from reported charges. The application panel bypassed the quick-action cache, so application cache efficiency is unknown."],
      ["Missing data",absenceGuide]]))),
    target("status-guide",panel("Deterministic check dimensions",definitions.checks,
      notes(Object.values(checkStatuses))+notes(Object.values(checkGuide))+
      caption("The dimension summary includes requirements awaiting semantic evidence. Those checks remain unobserved without an eligible assessment."))),
    target("retrieval-guide",panel("Retrieval & evidence","Prepared rankings use a frozen snapshot and reviewed labels. Application telemetry records availability.",
      notes([["Coverage@10",definitions.coverage],["Precision@10",definitions.precision],["Recall",definitions.recall],
        ["Admission","Only content surviving context limits can support a claim. An emitted summary may contain no verbatim parent text. Source links identify evidence for a relation but cannot establish topic fit."]])+
      notes(Object.values(evidenceFields))+
      "<h3>Retrieval trace events</h3>"+caption("Event counts describe processing steps. Several items can occur in one event.")+notes(Object.values(eventGuide)))),
    target("rubrics",panel("Semantic assessment criteria","The worksheet uses scoped qualitative readings. Some rows contribute to several dimensions.",
      notes([...Object.entries(dimensions),["Factual accuracy","Check technical correctness separately from support in the available evidence. Mark claims outside the evidence boundary as unassessed."]]))));
}
function evaluatorAssessment() {
  return stack(panel("Evaluation framework comparison","Ollama · Qwen 3.5 9B Q4_K_M · Small synthetic fixtures",
    table("Framework results",["Criterion","Method","Observed result"],[
      ["Completeness","DeepEval G-Eval","2/2 labels matched"],["Completeness","OpenEvals Boolean","1/2 labels matched"],
      ["Faithfulness","DeepEval Faithfulness","3/3 binary labels matched"],["Conversation","DeepEval Turn Relevancy","1.0 vs 0.5 on two fixtures"],
      ["Routing","AgentEvals","Duplicated native checks on four fixtures"]])+
    "<p>G-Eval identified the missing fact under a strict 10/10 rule. OpenEvals accepted the omission. This supported provisional use of G-Eval for completeness calibration.</p>"+
    disclosure("Framework limitations",caption("Faithfulness agreement masked confusion between unsupported and contradicted claims. Turn relevance cannot establish teaching quality. The application retained its own route checks. One judge and a single completeness pair limit generalization."))),
    panel("Evaluator model selection","Historical quote protocol · Exact agreement on accepted cases",
      table("Quote protocol",["Model and route","Accepted","Claim labels","Case labels","Adequate citations"],[
        ["Qwen 3.5 9B · Local","6/7","28/36","5/6","27/36"],
        ["Qwen 3.8 27B · DeepInfra FP8","7/7","45/46","7/7","42/46"],
        ["Gemma 4 31B IT · DeepInfra FP8","7/7","44/46","7/7","43/46"],
        ["GPT-OSS 20B · Groq","0/7","Not scored","Not scored","Not scored"]])+
      notes([["Quote extraction","Gemma alone supplied two accepted extraction drafts. It qualified for assisted development despite missing the original extraction and continuity-reason targets."],
        ["Answer spans","The later compact span protocol favored Qwen for reviewed drafts. Gemma omitted material details on a shared input. Both methods used structured extraction and verification, separate from G-Eval."],
        ["Scope","No four-way accepted comparison exists. On six shared cases, local Qwen, hosted Qwen and Gemma matched 28, 35 and 34 of 36 claim labels. A shared error credited an S4 passage to Mamba."]])),
    panel("Calibration and validation","Qwen 3.8 27B · OpenRouter / DeepInfra FP8 · 18 fixed observations",
      `<div class="grid three calibration"><div>Raw adequate attribution<strong>52/69</strong><small>12 partial · 5 irrelevant</small></div>
      <div>After reviewed corrections<strong>69/69</strong><small>AI-assisted citation repairs</small></div>
      <div>Manual validation coverage<strong>45/119</strong><small>Rows across 12/18 observations</small></div></div>`+
      "<p><strong>Corrections improved the reviewed record.</strong> Raw evaluator performance remains 52/69. Prior exposure, small populations and partial manual validation leave independent qualification and autonomous application grading unestablished.</p>"+
      disclosure("Calibration findings",notes([["Raw attribution","23/27 supplied and 29/42 dependent claims had adequate citations."],
        ["Agreement","Supplied agreement reached 27/27 claims and 6/6 cases. End-to-end agreement covered 4/4 cases. The 42 dependent claims lacked frozen row targets."],
        ["Reviewed findings","Extraction covered 21/21 material groups under locked alignment. Raw completeness reasons passed 2/2. Continuity reasons passed 1/2 before correction and 2/2 after."],
        ["Manually validated subset","14/27 supplied, 15/42 dependent, 8/42 extraction and 8/8 short-rubric items. The other 74 rows remain AI-assisted."],
        ["Evaluator resource usage","26,442 input and 8,627 output tokens · 6.61 s P50 generation · $0.020141925 reported charges."]]))),
    pilot());
}

function historyView() {
  const records=empirical.map(g=>{
    const rows=g.trials.flatMap(t=>t.rows);
    const submitted=rows.filter(r=>r.state==="Submitted").length;
    const date=new Date(g.date+"T00:00:00Z").toLocaleDateString("en-US",{dateStyle:"long",timeZone:"UTC"});
    return panel(esc(g.title)+(g===latest?" · Latest":""),
      `${date} · ${g.trials.length} trial${g.trials.length===1?"":"s"} · Application evaluation`,
      `<div class="numbers plan"><div>Planned<strong>${rows.length}</strong></div><div>Submitted<strong>${submitted}</strong></div><div>Useful outputs<strong>${rows.filter(r=>r.first!=null).length}</strong></div></div>
      <div class="fill"><b style="width:${100*submitted/rows.length}%"></b></div>`+
      caption(fmt(100*submitted/rows.length,1)+"% of planned turns submitted")+
      `<div class="shortcuts">${jump("configuration","Open evaluation",{evaluation:g.key})}${boundArms.includes(g)?comparisonJump("configuration","Compare configurations"):""}</div>`+
      disclosure("Trial records",table("Registered trials",["Trial","Trial ID","Date","Submitted / planned","Useful"],g.trials.map(t=>[
        jump("cases","Inspect "+t.trial,{evaluation:g.key,scope:t.trial,trial:t.trial,turn:t.rows[0].turn}),
        `<code>${esc(t.identity)}</code>`,t.date,t.rows.filter(r=>r.state==="Submitted").length+"/"+t.rows.length,t.rows.filter(r=>r.first!=null).length])))+
      disclosure("Configuration and controls",configurationMatrix([{name:esc(g.title),trials:g.trials}])));
  });
  const other=data.groups.filter(g=>!empirical.includes(g)).flatMap(g=>g.trials.map(t=>[
    esc(g.label.replace(/^WP\w+\s+/,"")),t.date,esc(t.identity),pretty(t.population),
    t.population==="Interrupted"?(t.checkpoint_observations==null?"Incomplete":t.checkpoint_observations+" saved observation"+(t.checkpoint_observations===1?"":"s")):
      t.rows.filter(r=>r.state==="Submitted").length+" scripted submits"]));
  return heading("Open a saved evaluation or inspect a verified comparison. Choosing a run leaves the deployment decision unchanged.")+
    stack(...records,review?panel("Reviewed comparison","Historical reference vs mixed-provider configuration · 45 planned turns each, drawn from the shared tasks",
      comparisonJump("configuration","Compare configurations")+" · "+comparisonJump("assessment","Deployment assessment")):"",
    other.length?disclosure("Diagnostic and interrupted runs",caption("Excluded from application totals. The scripted transport fixture exercised all 15 turns. The separate unaltered rehearsal submitted 13.")+
      table("Diagnostic records",["Record","Date","Run ID","Population","Saved evidence"],other)):"",
    caption("Latest follows the newest included application trial date. Selection order breaks ties."));
}
