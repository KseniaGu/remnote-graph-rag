
function rankingMetrics(indices) {
  const {labels,reference,candidate}=retrieval.chart;
  return indices.map(i=>[labels[i],reference[i],candidate[i]]);
}
function rankingPanel(summary=false) {
  const rows=rankingMetrics([4,3]);
  return panel(summary?"Retrieval quality":"Ranking quality", "9 paired cases · Reviewed top-ten results",
    legend(...pairLabels)+rows.map(([name,a,b],i)=>
      metric(esc(name),i?"precision":"coverage",change(b-a," pp"),dumbbell(a,b))).join("")+
    (summary?`<a class="more" href="${link("retrieval")}">Explore retrieval evidence ${icon("arrow")}</a>`:
    `<p class="context-note">Coverage cleared the 10 percentage point gain required for promotion. BERT lost two protected points, so legacy retrieval remains the default.</p>`+
    disclosureRows("Ranking quality",pairLabels,rows.map(([name,a,b])=>[esc(name),fmt(a,1)+"%",fmt(b,1)+"%"]))));
}

function overview() {
  const achievements=[
    ["repeat","Reproducible evaluation","Verified manifests bind each trial to its saved evidence. Repeated builds from the same inputs produced identical reports."],
    ["trace","Application observability","Stage traces separate routing, tools and model work from first useful output and final delivery."],
    ["shield","Workflow reliability","All four local-only checks prevented web access after the fix. Four separate control cases still passed."],
    ["studies","Grounded context","Only retained evidence earns support. Hybrid passages restored support for a missing concept on fixed candidates."]
  ];
  const support=metric("Positive points supported","support","<b class=\"gain\">+1 point</b>",
      bars([4,5],5,v=>v+"/5",["Baseline","Hybrid"]));
  const focus=metric("Graph focus","focus","",`<div class="replays" aria-hidden="true">${[1,2,3,4,5,6].map(n=>`<i class="${n<=4?"filled":""}"></i>`).join("")}</div>`);
  const clock=review?.clocks[0];

  return `<div class="headline"><h1>Evaluation overview</h1><span>Through ${esc(data.as_of)}</span></div>
    <p class="intro">How the assistant selects evidence, respects learner permissions and delivers answers, maps and tutoring.</p>
    <section class="achievements">${achievements.map(([symbol,title,text])=>`<div>${icon(symbol)}<div><h2>${title}</h2><p>${text}</p></div></div>`).join("")}</section>
    <h2 class="section-title">Experimental findings</h2>
    <div class="grid three">${rankingPanel(true)}
      ${panel("Evidence &amp; graph quality","Controlled replays · Fixed inputs",support+`<p>Both passed the negative control (1/1).</p>`+focus+
        "<p>4 of 6 maps dropped unrelated branches and kept the supported relation. Two used fallback.</p>"+`<div class="shortcuts more">${jump("context","Context evidence")}${jump("graphs","Graph replays")}</div>`)}
      ${clock?panel("Application responsiveness","30 matched outputs · Descriptive only",
        metric("Time to first useful output (P50)","useful",change((clock.candidate.median/clock.reference.median-1)*100,"%",true),
        bars([clock.reference.median,clock.candidate.median],15,seconds,armNames))+
        "<p>24 of 30 pairs were faster. Useful delivery fell from 39 to 30 of 45 planned turns and text-answer P90 worsened.</p>"+caption(deliveryNote)+
        `<a class="more" href="${link("performance",{evaluation:"compare"})}">Inspect comparison ${icon("arrow")}</a>`):
        panel("Application evaluation","","<p>No reviewed comparison included in this edition.</p>")}
    </div>
    ${disclosure("Findings data and populations",table("Overview findings",["Measure","Reference","Treatment","Population"],[
      ...rankingMetrics([4,3]).map(([k,a,b])=>[esc(k),fmt(a,1)+"%",fmt(b,1)+"%","9 Analyst pairs"]),
      ["Positive support","4/5","5/5","Fixed candidates"],["Negative control","1/1","1/1","Fixed candidates"],
      ["Graph focus","Unedited maps","4 focused, 2 fallback","6 positive replays"],
      ...(clock?[["Time to first useful output (P50)",seconds(clock.reference.median),seconds(clock.candidate.median),"30 pairs with matching output type"]]:[])
    ]))}
    <div class="capabilities"><strong>Evaluation methods</strong>
      ${jump("deterministic","Deterministic checks")} ${jump("semantic","Semantic assessment")} ${methodLink("evaluators","Evaluator calibration")}</div>
    <section class="panel adoption"><h2>Engineering decisions</h2>
      <dl><div><dt>Production defaults</dt><dd>OpenRouter, Analyst v6 and legacy Analyst retrieval. Routing safeguards and evidence accounting retained.</dd></div>
      <div><dt>Validated scope</dt><dd>Hybrid context passed fixed-candidate checks for experimental retrieval only. It is outside the production default. Graph focus remains opt-in.</dd></div>
      <div><dt>Experimental</dt><dd>Optimized ranking lost protected evidence. The mixed-provider configuration missed useful-delivery and stability requirements.</dd></div></dl>
      <details><summary>Trade-offs and prompt decisions</summary>
      <p>Hybrid formatting lost some BatchNorm implementation detail. A surviving summary counted once as an emitted payload, with zero verbatim parent text, no compact reference and no supporting witness. Off-topic negative-control maps persisted in both application configurations.</p>
      <p>Both v6/v7 latency decisions were inconclusive. V8 missed the technical accuracy safeguard. Qualitative review favored v6 for educational depth.</p></details>
    </section>
`;
}

function ranking() {
  const rows=rankingMetrics([0,1,2]);
  const recall=rows.map(([name,a,b])=>metric(esc(name),"recall",change(b-a," pp"),bars([a,b],100,v=>fmt(v,1)+"%"))).join("");
  const cost=metric("Median call duration","cost","",bars([.589,1.193],1.3,v=>fmt(v,3)+" s",pairLabels));
  const history=table("Original labels vs pooled overlay",["Case","Original legacy coverage","Pooled legacy coverage","Legacy P@10"],
    cases.map(c=>[esc(c.name),(c.originalCoverage??c.coverage[0])+"%",c.coverage[0]+"%",c.precision[0]+"%"]));
  return `<h1>Retrieval &amp; Ranking</h1>
    <p class="intro">Ranking quality and evidence coverage across nine paired Analyst cases.</p>
    <details class="setup"><summary>Experiment configuration</summary>
      <p>Can source-first retrieval improve coverage and ranking quality without losing protected evidence?</p><p><strong>Legacy</strong> uses vector similarity and bounded graph traversal. <strong>Optimized</strong> maps passages to parent sources, filters quarantined material, removes duplicates and selects source-backed relations.</p>
      <p>Same queries, encoder and frozen snapshot · Warm serial calls · Reranking off for both configurations</p></details>
    <div class="grid">${rankingPanel()}
      ${panel("Retrieval recall","Prepared benchmark · Complete return sets",legend(...pairLabels,"bars")+recall+
        '<div class="summary-line">Cases meeting all benchmark criteria <strong>2/9 → 3/9</strong></div>'+
        disclosureRows("Return-set recall",pairLabels,rows.map(([name,a,b])=>[esc(name),fmt(a,1)+"%",fmt(b,1)+"%"])))}
    </div>
    <div class="bar"><h2>Nine paired cases</h2>${legend(...pairLabels)}</div>
    ${caption("Percentage scales run from 0 to 100. Sort by case name or change in percentage points (pp).")}
    <table class="matrix"><caption class="sr">Legacy and optimized ranking quality</caption>
      <thead><tr>${[["name","Case"],["coverage","Coverage@10"],["precision","Weighted Precision@10"]].map(([key,label])=>
        `<th scope="col"><button data-sort="${key}">${label} ${icon("sort")}</button></th>`).join("")}</tr></thead>
      <tbody>${cases.map(c=>`<tr class="${c.detail?"protected":""}"><th scope="row">${c.detail?
        `<button data-bert aria-expanded="false" aria-controls="bert-detail">${icon("right")}${esc(c.name)}</button>`:esc(c.name)}</th>
        ${["coverage","precision"].map(k=>`<td><small>${k==="coverage"?"Coverage@10":"Weighted P@10"}</small>
          <div class="pair"><span>${c[k][0]}%</span>${paired(...c[k])}<span>${c[k][1]}%</span></div></td>`).join("")}</tr>
        ${c.detail?`<tr hidden id="bert-detail"><td colspan="3"><strong>Protected evidence · 6/6 to 4/6</strong> ${esc(c.detail)}</td></tr>`:""}`).join("")}</tbody>
    </table>
    <div class="grid secondary">
      ${panel("Computational cost","9 saved calls per configuration · Optimized retrieval took longer in every case",cost+
        disclosure("Individual timings",table("Saved retrieval calls",["Case","Legacy (s)","Optimized (s)"],
          cases.map(c=>[esc(c.name),...c.seconds.map(v=>fmt(v,3))]))))}
      ${panel("Deployment decision","Legacy retrieval remains the production default.",
        `<ul class="checks"><li>${icon("check")}9/9 eligible pairs, coverage gain ≥10 pp</li>
        <li>${icon("check")}Precision loss within 10 pp, zero forbidden hits</li>
        <li>${icon("check")}FastText retained 2/2 and Matryoshka 5/5</li>
        <li class="loss">${icon("cross")}BERT lost two required points (6/6 → 4/6)</li></ul>
        <button class="text" id="inspect">Inspect BERT evidence ${icon("arrow")}</button>`)}
    </div>
    <details class="panel"><summary>Original evaluation and annotation history</summary>
      <p><strong>Optimized ranking · Not scored originally.</strong> 25 of 63 optimized top-ten positions lacked labels. Every case had a gap, so neither ranked metric could be scored for optimized retrieval. Legacy had 54 of 54 labeled positions. Native recall and call timing remained eligible.</p>
      <p>Manual review added 25 relevance labels and 16 witness assignments to the unchanged rankings. Two newly covered VAE points raised legacy macro coverage from ${retrieval.ranking.originalCoverage}% to 62.6%. Legacy precision stayed at 38.9%. The pooled optimized results above preserve the original decision.</p>
      ${history}<p>Diffusion reached 90% weighted precision with zero top-ten coverage. All four optimized witnesses appeared at rank 12. Ranked coverage does not establish support after context clipping.</p></details>`;
}

function bindRanking() {
  const trigger=document.querySelector("[data-bert]");
  const detail=$("bert-detail");
  function bert(open) {
    detail.hidden=!open;
    trigger.setAttribute("aria-expanded",String(open));
  }
  trigger.onclick=()=>bert(detail.hidden);
  $("inspect").onclick=()=>{
    bert(true);
    trigger.focus();
    trigger.scrollIntoView({block:"center"});
  };
  const tbody=document.querySelector(".matrix tbody");
  const rows=[...tbody.rows].filter(r=>r!==detail);
  for (const control of document.querySelectorAll("[data-sort]")) {
    control.onclick=()=>{
      const k=control.dataset.sort;
      const previous=control.parentElement.getAttribute("aria-sort");
      const ascending=previous?previous==="descending":k==="name";
      document.querySelector(".matrix [aria-sort]")?.removeAttribute("aria-sort");
      control.parentElement.setAttribute("aria-sort",ascending?"ascending":"descending");
      const delta=c=>c[k][1]-c[k][0];
      const order=rows.map((_,i)=>i);
      order.sort((a,b)=>(ascending?1:-1)*(k==="name"?cases[a].name.localeCompare(cases[b].name):delta(cases[a])-delta(cases[b])));
      for (const i of order) {
        tbody.append(rows[i]);
        if (cases[i].detail) tbody.append(detail);
      }
    };
  }
}
