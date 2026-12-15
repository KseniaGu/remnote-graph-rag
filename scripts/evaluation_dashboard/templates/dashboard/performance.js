function stats(numbers) {
  const values = numbers.filter(Number.isFinite).sort((a,b)=>a-b);
  const n = values.length;
  return {n, min:values[0],max:values[n-1],
    median:n?(values[Math.floor((n-1)/2)]+values[Math.floor(n/2)])/2:null,
    p90:n>=20?values[Math.ceil(n*.9)-1]:null};
}

function usage(g) {
  const sum=getter=>{
    const values=g.submits.map(getter).filter(Number.isFinite);
    return values.length?values.reduce((a,b)=>a+b,0):null;
  };
  const attempts=sum(r=>r.metrics.provider_attempts);
  const retries=sum(r=>r.metrics.retries);
  const recorded=sum(r=>r.usage.total_tokens?.observed);
  const coverage=attempts && recorded!=null?rate(recorded,attempts):null;
  const paid=sum(r=>r.paid?.attempts);
  const cost=sum(r=>r.paid?.usd);
  const reasoning=sum(r=>r.paid?.reasoning_tokens);
  const completion=sum(r=>r.usage.output_tokens?.subtotal);
  const split=completion>0 && reasoning!=null && reasoning<=completion &&
    g.submits.every(r=>(r.paid?.attempts??0)===r.usage.output_tokens?.observed && (!r.paid || r.paid.reasoning_tokens!=null));
  function tokenRow(label,key) {
    const n=sum(r=>r.usage[key]?.observed);
    const value=sum(r=>r.usage[key]?.subtotal);
    const scope=n===recorded?"":` · ${n??"?"}/${attempts??"?"} attempts`;
    return `<div class="summary-line">${label}${scope}<strong>${n && value!=null?count(value):"Unavailable"}</strong></div>`;
  }
  return `<section class="panel usage"><h3>${g.name}</h3>
    <div class="numbers"><div>Provider attempts<strong>${attempts??"Unavailable"}</strong></div>
      <div>Retries<strong>${retries??"Unavailable"}</strong></div>
      <div>Usage coverage<strong>${coverage==null?"Unavailable":fmt(coverage,1)+"%"}</strong></div></div>
    <div class="fill"><b style="width:${coverage??0}%"></b></div>
    ${caption(recorded==null?"Token accounting unavailable.":`Total tokens recorded for ${recorded} of ${attempts??"unknown"} provider attempts.`)}
    ${tokenRow("Input tokens","input_tokens")}${tokenRow("Completion tokens","output_tokens")}
    ${split?`<div class="fill split"><b style="width:${rate(reasoning,completion)}%"></b></div>
      <div class="legend bars"><span><i class="ref"></i>Other completion · ${count(completion-reasoning)}</span>
      <span><i class="cand"></i>Included reasoning · ${count(reasoning)}</span></div>`:""}
    ${paid && cost!=null?`<details><summary>Partial cost estimate</summary><p>$${fmt(cost,8)} at uncached rates for ${paid} Groq calls only. Provider charges and total application cost are unavailable. Interrupted runs are excluded.</p></details>`:""}
  </section>`;
}

const rate=(b,a)=>a?100*b/a:null;
const seconds=n=>n==null?"Unavailable":fmt(n)+" s";
const byArm=(clock,k)=>[clock.reference[k],clock.candidate[k]];
const submittedStats=(g,key)=>stats(g.submits.map(r=>r[key]));
function timeBars(name,key,values,max) {
  const [a,b]=values;
  const percent=a && b!=null?change(rate(b-a,a),"%",true):"";
  return metric(name,key,percent,bars(values,max,seconds));
}

function aggregates(groups) {
  const compare=groups.length===2;
  const first=compare?byArm(review.clocks[0],"median"):groups.map(g=>submittedStats(g,"first").median);
  const last=compare?byArm(review.clocks[3],"median"):groups.map(g=>submittedStats(g,"terminal").median);
  const maxTime=Math.max(1,...first,...last);
  const labels=groups.map(g=>g.name);
  const key=compare?legend(...labels,"bars"):caption(labels[0]);
  const latency=panel("Response latency"+info(compare?"relative":"latency","Response latency"),compare?
    "30 matched pairs · Matching useful output type":"Recorded events among submitted turns",
    key+timeBars("Time to first useful output (P50)","useful",first,maxTime)+timeBars("Time to final outcome (P50)","terminal",last,maxTime)+
    disclosureRows("Response latency",labels,[["Time to first useful output",...first.map(seconds)],["Time to final outcome",...last.map(seconds)]]));
  const rates=groups.map(g=>rate(g.first,g.rows.length));
  const delivery=panel("Useful delivery"+info("delivery","Useful delivery"),deliveryNote,
    groups.map((g,i)=>`<div class="rate"><div class="summary-line">${g.name} · ${g.first}/${g.rows.length}<strong>${rates[i]==null?"Unavailable":fmt(rates[i],1)+"%"}</strong></div>
      <div class="fill" aria-hidden="true"><b style="width:${rates[i]??0}%"></b></div></div>`).join("")+
    (compare?`<p>${change(rates[1]-rates[0]," pp")} · Six skipped follow-ups</p>`:"")+
    caption("Submitted · "+groups.map(g=>g.name+" "+g.submits.length+"/"+g.rows.length).join(" · "))+
    disclosure("Plan and submissions",'<div class="plan-data">'+table("Delivery coverage",["Turns",...groups.map(g=>g.name)],[
      ["Planned",...groups.map(g=>g.rows.length)],["Submitted",...groups.map(g=>g.submits.length)],
      ["Useful",...groups.map(g=>g.first)],["Skipped",...groups.map(g=>g.rows.filter(r=>r.state==="Withheld").length)]
    ])+"</div>"+
      (compare?"<p>The initial local-only limitation did not establish an answer to continue from. Both follow-ups were skipped in each of three trials. No latency was recorded for them.</p>":"")));
  const tail=compare?byArm(review.clocks[0],"p90"):groups.map(g=>submittedStats(g,"first").p90);
  const answers=groups.map(g=>stats(g.submits.filter(r=>r.delivery==="answer").map(r=>r.first)));
  const text=compare?byArm(review.clocks[1],"p90"):answers.map(s=>s.p90);
  const highest=Math.max(1,...tail,...text);
  const maximum=compare?byArm(review.clocks[0],"max"):groups.map(g=>submittedStats(g,"first").max);
  const stability=panel("Delivery stability"+info("tail","P90"),compare?
    "Time to first useful output · 30 matched pairs, 21 answers":`Time to first useful output · ${groups[0].first} events, ${answers[0].n} answers`,
    key+timeBars("Overall P90","",tail,highest)+timeBars("Text-answer P90","",text,highest)+
    disclosureRows("Stability",labels,[["Overall P90",...tail.map(seconds)],["Text P90",...text.map(seconds)],["Overall maximum",...maximum.map(seconds)]]));
  return `<div class="grid three">${latency}${delivery}${stability}</div>
    ${compare?`<div class="result"><strong>The mixed-provider configuration remains experimental.</strong> Faster median delivery came with fewer recorded outputs and a slower text-answer tail. The matched maximum rose from ${seconds(maximum[0])} to ${seconds(maximum[1])}.</div>`:""}`;
}

const metrics=["Time to first useful output","Time to final outcome"];
const populations=[
  "All comparable useful outputs","Text answers","Graphs",
  "All comparable useful outputs","Same outcome, including notices","Structurally comparable turns"
];
// Add percentiles only with an approved eligibility rule and matching saved summaries.
const statistics=[["P50","median",1],["P90","p90",20],["Maximum","max",1]];
function latencyTable(groups,measures,matched) {
  const headings=["Statistic",...groups.map(g=>g.name)];
  if(matched) headings.push("Change"+info("change","Change"));
  return table("Latency statistics",headings,statistics.map(([label,key,minimum])=>{
    const values=measures.map(m=>m.n>=minimum?m[key]:null);
    const row=[label+info(key,label),...values.map(seconds)];
    const [a,b]=values;
    if(matched) row.push(a && b!=null?change(rate(b-a,a),"%",true):"Unavailable");
    return row;
  }));
}

function performanceView(groups) {
  const comparing=groups.length===2;
  const active=empirical.find(g=>g.key===state.evaluation);
  const candidateAlone=active && active===boundArms[1];
  const label=comparing?`Historical reference vs mixed-provider configuration · 3 trials · 45 planned turns per configuration`:
    `${active===latest?"Latest evaluation":"Historical evaluation"} · ${esc(active.title)} · ${active.trials.length} ${active.trials.length===1?"trial":"trials"} · ${groups[0].rows.length} planned turns`;
  return `<h1>Performance &amp; Resources</h1>
    <p class="intro">${label}</p>
    ${caption(comparing?"Application-level measurement"+info("application","Application measurement")+" · Descriptive comparison"+info("package","Configuration comparison"):
      "Application-level measurement"+info("application","Application-level measurement")+" · "+(boundArms.includes(active)?"A reviewed comparison is available above.":"No reviewed comparison is attached to this evaluation."))}
    <div class="${candidateAlone?"candidate-only":""}">${aggregates(groups)}</div>
    <section class="panel exploration ${candidateAlone?"candidate-only":""} "><h2>Latency analysis</h2><div id="analysis"></div>

    </section>
    <h2 class="section-title">Resource Usage${info("tokens","Usage coverage")}</h2>
    ${caption("All submitted turns · Partial token subtotals cannot establish savings across configurations.")}
    <div class="grid resources ${groups.length===1?"solo":""} ${candidateAlone?"candidate-only":""}">${groups.map(usage).join("")}</div>`;
}

function distribution(groups) {
  const matched=state.population==="paired";
  const metric=state.clock<3?"first":"terminal";
  const clock=matched?review.clocks[state.clock]:null;
  const observed=groups.map(g=>g.submits.map(r=>[r.trial,r.turn,r[metric],r.delivery]));
  const measures=clock?[clock.reference,clock.candidate]:observed.map(rows=>stats(rows.map(r=>r[2])));
  const metricIndex=metric==="first"?0:1;
  const population=metrics[metricIndex]+" · "+(matched?populations[state.clock]:"Submitted observations");
  const detail=clock?table(population,["Trial","Turn",...armNames,"Change (s)"],
    clock.points.map(([trial,turn,a,b])=>[trial,caseLink(trial,turn),fmt(a),fmt(b),signed(b-a)])):
    table(population,["Configuration","Trial","Turn","Outcome","Seconds"],observed.flatMap((rows,i)=>
      rows.map(([trial,turn,v,out])=>[groups[i].name,trial,caseLink(trial,turn),esc(out??"Unavailable"),fmt(v)])));
  const eligible=matched?`${clock.delta.n} matched pairs`:measures.map((m,i)=>`${groups[i].name} · ${m.n}/${groups[i].submits.length} submissions`).join(" · ");
  const options=matched?populations.map((label,i)=>Math.floor(i/3)===metricIndex?
    `<option value="${i}" ${state.clock===i?"selected":""}>${label} (${review.clocks[i].delta.n})</option>`:"").join(""):"";
  const toggle=groups.length===2?`<div class="segment" aria-label="Timing population" role="group">
    <button data-pop="paired" aria-pressed="${matched}">Matched pairs</button>
    <button data-pop="submitted" aria-pressed="${!matched}">Submitted observations</button></div>`:"<strong>Submitted observations</strong>";
  $("analysis").innerHTML=`<div class="bar">${toggle}</div>
    <div class="filters"><fieldset><legend>Latency metric</legend>${metrics.map((label,i)=>
      `<label><input type="radio" name="metric" value="${i}" ${metricIndex===i?"checked":""}>${label}</label>`).join("")}</fieldset>
      ${matched?`<div class="population"><div><label for="population">Comparison population</label>${info("population"+state.clock,"Comparison population")}</div>
        <select id="population">${options}</select></div>`:""}</div>
    <h3>Latency statistics</h3>${caption(esc(population)+" · "+eligible)}
    <div class="latency">${latencyTable(groups,measures,matched)}</div>
    ${clock?`<div class="numbers"><div>Median by configuration (P50)<strong>${fmt(clock.reference.median)} → ${seconds(clock.candidate.median)}</strong></div>
      <div>Paired change (P50) ${info("paired","Median paired change")}<strong>${signed(clock.delta.median)} s</strong></div>
      <div>${armNames[1]} faster<strong>${clock.faster}/${clock.delta.n}</strong></div></div>
      ${caption(armNames[1]+" minus historical in seconds · Negative is faster"+(state.clock===5?" · Includes seven changed outcomes":""))}`:""}
    <div class="bar"><div class="legend">${clock?'<span><i class="fast"></i>Faster</span><span><i class="slow"></i>Slower</span>':groups.length===2?legend(...armNames):""}
      <span><i class="dash"></i>${clock?"Paired change (P50)":"P50"}</span></div>
      <button id="range" aria-pressed="${state.focus}">${state.focus?"Show full range":clock?"Focus ±15 s":"Focus 0–30 s"}</button></div>
    <div id="plot" role="img" aria-label="${esc(population)} in seconds. Open a point or use the individual times table to inspect a case."></div>
    <p id="range-note" class="caption"></p>
    ${clock?caption("Difference between configuration P50 values "+signed(clock.candidate.median-clock.reference.median)+" s · Paired changes are calculated before rounding."):""}

    ${disclosure("Individual times in seconds",detail)}`;
  function update(changes,selector) {
    Object.assign(state,changes);
    const {population,clock,focus}=state;
    history.replaceState(null,"",link("performance",{population,clock,range:focus?"focus":"all"}));
    closeTip();
    if ($("plot").data) Plotly.purge($("plot"));
    distribution(groups);
    bindTips();
    document.querySelector(selector).focus({preventScroll:true});
    $("message").textContent=$("analysis").querySelector(".caption").textContent+" · "+$("range-note").textContent;
  }
  for (const button of document.querySelectorAll("[data-pop]")) button.onclick=()=>{
    if(button.dataset.pop!==state.population) update({population:button.dataset.pop,clock:state.clock<3?0:3,focus:false},'[data-pop][aria-pressed="true"]');
  };
  for (const radio of document.querySelectorAll('input[name="metric"]')) {
    radio.onchange=()=>update({clock:Number(radio.value)*3,focus:false},'input[name="metric"]:checked');
  }
  if(matched) $("population").onchange=e=>update({clock:Number(e.target.value),focus:false},"#population");
  $("range").onclick=()=>update({focus:!state.focus},"#range");

  plot(clock,observed,groups,measures);
}


function plot(clock,observed,groups,measures) {
  const trials=clock?[...new Set(clock.points.map(p=>p[0]))]:[];
  const labels=clock?trials.map(t=>"Trial "+t):groups.map(g=>groups.length===1?"Selected":g.name);
  const series=clock?trials.map(t=>clock.points.filter(p=>p[0]===t).map(([trial,turn,a,b])=>[trial,turn,b-a])):observed;
  const target=$("plot");
  const compact=target.clientWidth<520;
  const lanes=compact?9:7;
  const range=clock?[-15,15]:[0,30];
  const outside=x=>state.focus && (x<range[0]||x>range[1]);
  const annotations=[],shapes=[];
  let clipped=0;
  const traces=series.map((rows,i)=>{
    const points=rows.filter(p=>Number.isFinite(p[2])).sort((a,b)=>a[2]-b[2]);
    const values=points.map(p=>p[2]);
    // Stagger nearby measurements without changing the time axis.
    const y=points.map((_,j)=>i+((j%lanes)-(lanes-1)/2)*(.86/lanes));
    clipped+=values.filter(outside).length;
    const candidate=i===1 || (groups.length===1 && state.evaluation===boundArms[1]?.key);
    const index=points.findIndex(([t,k])=>t===2 && k==="stuck-quiz.t3");
    if(index>=0 && (clock||candidate) && !outside(values[index])) {
      annotations.push({x:values[index],y:y[index],ax:-64,ay:y[index]<0?24:-25,arrowhead:0,
        text:`Quiz T2 · ${clock?signed(values[index]):fmt(values[index])} s`,bgcolor:"#ffffff",borderpad:3,font:{size:12,color:"#92382a"}});
    }
    const median=clock?clock.delta.median:measures[i].median;
    if(median!=null && !outside(median)) shapes.push({type:"line",x0:median,x1:median,y0:i-.45,y1:i+.45,
      layer:"below",line:{color:"#34374a",width:2,dash:"dot"}});
    return {type:"scatter",mode:"markers",x:values,y,customdata:points.map(([trial,turn])=>[trial,turn]),
      text:points.map(([t,k])=>`Trial ${t} · ${esc(k)}`),
      hovertemplate:"%{text}<br>%{x:.2f} s<extra></extra>",
      marker:{size:compact?7:9,line:{width:1},symbol:clock?values.map(v=>v>0?"diamond":"circle"):candidate?"diamond":"circle-open",
        color:clock?values.map(v=>v>0?"#bc482c":v<0?"#08756e":"#52647a"):candidate?"#08756e":"#3e62b5"}};
  });
  $("range-note").textContent=state.focus?`${clipped} points outside this range. Medians, summaries and tables use the full population.`:"";
  if (!traces.some(t=>t.x.length)) {target.textContent="No recorded times for this latency metric.";return;}
  const limits=traces.flatMap(t=>t.x);
  const extent=Math.max(...limits)-Math.min(0,...limits);
  const ticks=state.focus?(clock?5:10):extent>110?40:extent>60?20:extent>25?10:extent>12?5:2;
  Plotly.newPlot(target,traces,{
    annotations,shapes,showlegend:false,height:64+labels.length*(compact?102:78),margin:{l:74,r:22,t:14,b:42},
    font:{family:getComputedStyle(document.body).fontFamily,size:13,color:"#364f59"},
    xaxis:{ticksuffix:" s",...(compact?{dtick:ticks}:{nticks:9}),fixedrange:true,...(state.focus?{range}:{rangemode:"tozero"}),gridcolor:"#dce6e6",zerolinecolor:"#8190a3"},
    yaxis:{fixedrange:true,range:[labels.length-.55,-.55],tickvals:labels.map((_,i)=>i),ticktext:labels,zeroline:false,gridcolor:"#e0e8e8"}
  },{displayModeBar:false,responsive:true});
  target.on("plotly_click",event=>{
    const [trial,turn]=event.points[0].customdata;
    location.hash=link("cases",{trial,turn});
  });
}
