function contextView() {
  const chart=data.studies.find(s=>s.title==="Context construction").chart;
  const treatment=(i,title,subtitle,labels,detail)=>{
    const values=[chart.reference[i],chart.candidate[i]];
    const controls=[chart.reference[i+1],chart.candidate[i+1]];
    return panel(title,subtitle,
      metric("Positive points supported","support","",bars(values,5,v=>v+"/5",labels))+
      metric("Negative control","","",bars(controls,1,v=>v+"/1",labels))+
      `<p>${detail}</p>`+disclosureRows(title,labels,[["Positive",...values.map(n=>n+"/5")],["Negative",...controls.map(n=>n+"/1")]]));
  };
  return heading("Can the assistant keep decisive evidence when the context budget cuts a source short?")+
    stack(grid(
      treatment(0,"Emission verification","Paired accounting check · After clipping",["Before","After"],
        "Only surviving content earns support. Repeated attempts can admit a body later. Compact references must resolve to emitted bodies."),
      treatment(2,"Hybrid passages","Fixed candidates · Same five positive points",["Baseline","Hybrid"],
        "One additional witness survived. Both configurations correctly left the missing sine-wave example unsupported.")),
    panel("What survived the context limit","Accepted for experimental optimized retrieval only. Legacy Analyst retrieval remains the default.",
      notes([
        ["Ridge regression","A passage from the first source explicitly established positive definiteness. Distillation and MC Dropout retained support."],
        ["Batch normalization","The gradient sum remained supported, but the hybrid lost useful backward-pass implementation detail."],
        ["Fourth source","A summary survived where parent text was cut. This counts once among seven emitted payloads. It supplied zero verbatim parent text, zero compact references and zero supporting witnesses."]
      ])+caption("The checks measure evidence admission. Generated answer quality requires a separate review.")));
}

function workflow() {
  return heading("Does the assistant respect the learner’s scope when a lookup fails or the request is ambiguous?")+
    stack(grid(panel("Local-only requests","Two coordinated requests × two Researcher entry paths",
      metric("Executions reaching the web fixture","","",bars([4,0],4,n=>n+"/4",["Before","After"]))+
      "<p>All four corrected executions made one local lookup each and stopped on a genuine miss. All four period-separated controls passed before and after.</p>"),
    panel("Clarify before acting","Offline fixtures · Provider attempts",
      table("Ambiguous requests",["Route","Before","After"],[["Automatic lookup",4,1],["Researcher",3,1],["Map lookup",2,1]])+
      caption("All three corrected routes stopped before tool dispatch."))),
    panel("Routing safeguards","Retained after offline verification",
      notes([
        ["Invalid or absent tool","Record a selection failure. A missing call cannot establish that local evidence is absent."],
        ["Completed miss","A valid empty lookup can end in a local limitation. Web fallback requires permission."],
        ["Explicit modality","Preserve a requested explanation or sourced map. Keep the topic when a follow-up switches to a graph."],
        ["Ambiguous intent","Ask for clarification before automatic retrieval, research or a graph lookup."],
        ["Same session","After clarification, permitted research followed one local miss. A local-only second turn stopped after one lookup."]
      ])),
    generatedExamples("Generated behavior",[
      ["EAGLE","clarify-ambiguity.t1","The candidate clarified before tools in 3/3 trials. The historical configuration exhausted sources in 3/3. Neither notice counts as useful output."],
      ["Medusa","resolve-term.t1","No tool call led to a truthful limitation but a task failure in all three trials. Six follow-ups lost their required branch."]
    ]));
}

function generatedExamples(title,rows) {
  return review?panel(title,"Separate application comparison · Three trials per configuration",
    notes(rows.map(([name,turn,detail])=>[jump("cases",name,{evaluation:"compare",trial:1,turn}),detail]))):"";
}

function graphs() {
  return heading("Can a map lose unrelated branches without losing the relationship the learner asked about?")+
    stack(graphReplay(),grid(panel("4 of 6 maps focused","Fixed evidence · Six positive Mamba replays",
      metric("Unrelated branches removed","focus","",'<div class="replays" aria-hidden="true">'+'<i class="filled"></i>'.repeat(4)+'<i></i><i></i></div>')+
      "<p>Four edits kept the focal family, directed sourced relation and relevant details. Two conservative fallbacks preserved the original map. Focus remains opt-in.</p>"),
    panel("Safety controls","Three negative replays and targeted checks",
      notes([["RetNet","All three historical controls lacked focal evidence. Pruning cannot supply a missing relation."],
        ["Orion","Kept the legitimate comparison and its synthetic edge."],["Empty map","Preserved the limitation instead of fabricating a graph."]]))),
    generatedExamples("Generated maps",[
      ["Direct map","direct-map.t1","Both configurations retained the Mamba family relation. Unrelated branches remained even with source links."],
      ["Follow-up","explain-to-map.t2","Both resolved the prior topic. The six positive map pairs reached first useful output sooner overall (P50 6.72 → 2.13 s). Focus varied."],
      ["Negative control","local-map-miss.t1","Both returned off-topic RetNet maps in 3/3 trials. Presentation time includes these maps regardless of correctness."]
    ]));
}

function graphReplay() {
  const {nodes,edges,removed}=data.studies.find(s=>s.replay).replay;
  // Fixed positions keep retained nodes aligned. The accepted replay removes
  // exactly the named nodes and incident edges from the recorded map.
  const xy=[[57,76],[122,122],[205,40],[288,122],[205,201],[54,266],[161,266],[262,266],[365,266],[352,49],[383,156],[57,23]];
  const labels=["Directory","Mamba","Selective SSM","State space model","Llama","Query groups","RMSNorm","Rotary position","SwiGLU","Matrices","S4","S4 guide"];
  const focal=(a,b)=>a===1 && b===3;
  const removedEdge=([a,b])=>removed.includes(a)||removed.includes(b);
  function diagram(after) {
    const visible=edges.filter(e=>!after||!removedEdge(e));
    const id=after?"kept":"all";
    const colors=["#5c708b","#08756e","#ac523c"];
    const defs=colors.map((c,i)=>`<marker id="${id}${i}" viewBox="0 0 8 8" markerWidth="6" markerHeight="6" refX="7" refY="4" orient="auto-start-reverse"><path d="M0 0L8 4L0 8Z" fill="${c}"/></marker>`).join("");
    const paths=visible.map(([a,b,relation,synthetic])=>{
      const [x,y]=xy[a],[u,v]=xy[b];
      const d=Math.hypot(u-x,v-y),gap=12/d;
      const path=a===3 && b===1?"M278 129 Q205 176 132 129":`M${x} ${y} L${u+(x-u)*gap} ${v+(y-v)*gap}`;
      const color=focal(a,b)?1:removedEdge([a,b])?2:0;
      return `<path d="${path}" stroke="${colors[color]}" stroke-width="${color===1?3:1.65}" ${synthetic?'stroke-dasharray="5 4"':""} fill="none" marker-end="url(#${id}${color})"/>`;
    }).join("");
    const points=xy.map(([x,y],i)=>{
      if(after && removed.includes(i))return "";
      const color=removed.includes(i)?2:i===1||i===3?1:0;
      return `<circle cx="${x}" cy="${y}" r="${color===1?10:7}" fill="${colors[color]}" stroke="white" stroke-width="2"/>
        <text x="${x+(i===1?-17:i===3?21:0)}" y="${y+([0,1,3,5,6,7,8,10].includes(i)?25:-12)}">${labels[i]}</text>`;
    }).join("");
    return `<div><h3>${after?"Focused replay":"Original map"}</h3>${caption((nodes.length-(after?removed.length:0))+" nodes · "+visible.length+" source-linked edges")}
      <svg class="replay" role="img" aria-label="${after?"Focused":"Original"} Mamba map. Directed relations listed below." viewBox="0 -5 420 ${after?207:313}"><defs>${defs}</defs>${paths}${points}<text x="205" y="113">is a</text></svg></div>`;
  }
  return panel("Mamba retains its directed family link","Fixed evidence · Trial 1 direct map · Five unrelated nodes removed",
    grid(diagram(false),diagram(true))+
    '<div class="key graph-key"><span>Focal relation</span><span>Removed branch</span><span>Synthetic association</span></div>'+
    caption("Every edge in this replay carries a source link. Seven of the eight retained edges are non-synthetic. Attribution alone cannot establish relevance.")+
    disclosure("Directed relations and replay evidence",caption("Shortened labels and a shared layout show the saved topology. SSM means state space model. Dashed edges represent synthetic associations.")+
      table("Trial 1 directed edges",["From","Relation","To","Type","Replay"],edges.map(e=>[nodes[e[0]],e[2],nodes[e[1]],e[3]?"Synthetic":"Non-synthetic",removedEdge(e)?"Removed":"Retained"]))));
}

const modelNames={
  "NVIDIA":"Nemotron 3.5 Super VL", "Groq 20B":"GPT-OSS 20B",
  "Groq 120B":"GPT-OSS 120B","DeepSeek 1017":"DeepSeek V4.1 Flash"
};
const clientHeaders=["Time to first<br>visible text (s)","Completion<br>latency (s)","Input tokens","Completion tokens","Reasoning tokens","Characters"];
const clientValues=x=>[x.visible==null?"N/A":fmt(x.visible),fmt(x.duration),...[x.inputs,x.completion,x.reasoning,x.characters].map(count)];
const spend=x=>"$"+esc(x.cost)+(x.estimated?" estimated":" reported");
function models() {
  const screen=data.studies.find(s=>s.title==="Model selection");
  const cards=["Orchestrator","Retriever","Analyst"].map((role,i)=>{
    const rows=screen.cells.filter(r=>r.role===role);
    const finding=[
      "Both passed every route. GPT-OSS 20B advanced to integration testing.",
      "Both produced 6/6 native tool calls but passed only 4/6 workload checks. The requirement was 6/6.",
      "Keep Nemotron. DeepSeek met the quality requirement but cleared the latency target on only one workload."
    ][i];
    const scale=Math.ceil(Math.max(...rows.map(x=>x.duration)));
    const chart=rows.map(r=>`<div class="model"><div>${modelNames[r.name]} <b class="${r.quality===6?"gain":"loss"}">${r.quality}/6</b></div>
      <div class="bar-row"><div><b style="width:${100*r.duration/scale}%"></b></div><strong>${seconds(r.duration)}</strong></div></div>`).join("");
    return panel(role,`Checks passed · P50 completion (0–${scale} s)`,chart+`<p>${finding}</p>`);
  });
  const totals=screen.cells.map(x=>[x.role+" · "+modelNames[x.name],x.quality+"/6",...clientValues(x),spend(x)]);
  const details=screen.cells.flatMap(x=>x.workloads.map(w=>[w.name+" · "+modelNames[x.name],w.quality+"/2",...clientValues(w),spend(w)]));
  const heatmap=table("Checks passed in two repeats",["Role and model",...[1,2,3].map(i=>`<span class="wide-word">Workload </span>${i}`)],screen.cells.map(x=>[x.role+" · "+modelNames[x.name],
    ...x.workloads.map(w=>`<span class="tile score-${w.quality}"><span class="wide-word">${w.name} · </span>${w.quality}/2</span>`)]));
  return heading("Which roles can respond faster while still meeting every workload requirement?")+
    stack(`<div class="grid three">${cards.join("")}</div>`,
    panel("Role-level benchmark results"+info("client","Model-client timing"),"42 requests · Three workloads per role · Two repeats · Provisional AI-assisted assessments",
      '<div class="heat workloads">'+heatmap+'</div>'+
      "<p><strong>Shared Retriever failure.</strong> Both models exceeded the query limit on the same workload. The benchmark tested tool selection without executing retrieval.</p>"+
      disclosure("Workload findings",notes([
        ["Orchestrator","O1 honors a map request during tutoring. O2 flags ambiguity. O3 continues the hint sequence. Both models passed all three twice."],
        ["Retriever","R1 required one AdamW query. Both models requested two in both repeats. R2 preserved the graph request and R3 the Medusa verification context."],
        ["Analyst","A1 tests index access, A2 transaction isolation and A3 directed evidence. GPT-OSS 120B failed both A2 repeats. DeepSeek improved latency sufficiently only on A1."]
      ]))+
      disclosure("Models and measurement",table("Model routes",["Model","Version","Access","Serving provider"],[
        ["Nemotron","3.5 Super VL · free","OpenRouter","NVIDIA"],["GPT-OSS","20B and 120B","Direct","Groq"],["DeepSeek","V4.1 Flash 1017","OpenRouter","DeepInfra"]])+
        caption("Serial synthetic requests used fresh connections. Times, tokens and visible characters are medians. Compare within each role’s scale. Non-streaming requests have no first visible text metric. Cache conditions varied. Masked workload judgments lack independent validation."))+
      disclosure("Configuration timing, usage and cost",caption("Usage covers all 42 requests. Completion includes reasoning. Groq costs use tariff estimates. Other amounts are reported charges summed over requests.")+table("Role results",["Configuration","Checks",...clientHeaders,"Cost"],totals))+
      disclosure("Workload timing, usage and cost",caption("Medians per workload and cost across both repeats. Reasoning is included in completion.")+table("Two repeats per workload",["Workload","Checks",...clientHeaders,"Cost"],details))),
    panel("Deployment decision","The mixed-provider configuration remains experimental.",
      notes([["Role evaluation","GPT-OSS 20B advanced provisionally for both controllers despite the unresolved Retriever failure."],
        ["Offline integration","Scripted tests verified routing and accounting across 18 Groq calls and seven NVIDIA reservations. Fixture timing cannot predict live service."],
        ["Application","Useful delivery and stability missed requirements. "+(review?jump("assessment","Review the comparison",{evaluation:"compare"}):"")]])),
    panel("Independent streaming probes"+info("client","Streaming probes"),"Nemotron 3.5 Super VL · One model-client dispatch per input",
      table("Visible chunks",["Input","Time to first visible text","Duration","Chunks","Gap P50","Input tokens","Completion","Reasoning"],[
        ["Short","1.576 s","1.685 s",6,"2.992 ms",28,116,93],["Long","7.758 s","10.381 s",117,"1.906 ms",48,1391,925]])+
      caption("Five short gaps spanned 1.508–69.112 ms. The 116 long gaps spanned 0.652–363.981 ms. These are visible chunk intervals, independent of token and application timing.")));
}

function prompts() {
  const {chart,cells}=data.studies.find(s=>s.title==="Prompt engineering");
  const pair=(i,name)=>metric(name,"","",bars([chart.reference[i],chart.candidate[i]],50,seconds,["v6","v7"]));
  const findings=[
    ["Index selection","v8 reached both timing milestones first.","v8 preserved the mechanism and qualifications with 26% fewer characters than v6. v7 was shortest."],
    ["Transaction accuracy","v8 made a material factual error.","v8 contradicted snapshot isolation by allowing a read of uncommitted state. Its shorter walkthrough failed the technical accuracy safeguard."],
    ["Directed evidence","v8 started earlier than v7 but finished later.","v8 attributed the directed edge and included the learning rate. It added 1,244 characters relative to v7."]
  ];
  return heading("Analyst v6 remains the default for its educational depth in qualitative review. Both v7 adoption tests were inconclusive. v8 failed the accuracy safeguard.")+
    stack(grid(panel("Application delivery","Pair 3 only · Eligible application times",
      pair(0,"Time to first useful output")+pair(1,"Time to final outcome")+"<p>Only one pair qualified. Across the wider plan, useful delivery rose from 10/12 to 12/12 descriptively.</p>"),
    panel("Equal Analyst input","Workflow stage only · Two eligible pairs",pair(2,"Pair 2")+pair(3,"Pair 3")+
      "<p>Pair 2 had different upstream queries. Its matched Analyst input qualifies only at this stage.</p>")),
    panel("Prompt-version benchmark"+info("client","Model-client timing"),"Three workloads · Three versions · Nine Nemotron 3.5 Super VL streams",
      legend("Time to first visible text","Remaining generation time","bars")+
      findings.map(([title,body],i)=>`<div class="workload"><h3>${title}</h3>${cells.slice(i*3,i*3+3).map(r=>
        `<div class="stream"><b>${r.version}</b><span aria-hidden="true"><i style="width:${100*r.duration/45}%"><i style="width:${100*r.visible/r.duration}%"></i></i></span>${seconds(r.duration)}</div>`).join("")}<p class="${i===1?"loss":""}">${body}</p></div>`).join("")+
      caption("One observation per cell on a shared 45 s scale. These timings cannot establish a general prompt effect.")+
      disclosure("Detailed quality findings",caption("Provisional AI-assisted judgments. The separate qualitative preference for v6 concerned instruction and interview preparation.")+notes(findings.map(([name,,detail])=>[name,detail])))+
      disclosure("Timing, usage and visible length",caption("All nine streams recorded usage. Reasoning is included in completion. Low reasoning was retained. The proposed comparison with reasoning disabled was never collected.")+table("Prompt workload cells",["Workload",...clientHeaders],cells.map((r,i)=>[findings[Math.floor(i/3)][0]+" · "+r.version,...clientValues(r)])))));
}
