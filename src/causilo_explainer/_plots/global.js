const globalData = data.globalEffects, group = el("group"), measure = el("measure");
function summarizeGroup(){
  if(!globalData) return;
  const selected=globalData.groups[group.value], paired=measure.value==="pairs";
  const values=selected[measure.value], body=el("global-rows");
  const unit=n=>probability?(n*100).toFixed(2)+" pp":format(n);
  const sample=globalData.groups[0].count;
  el("global-name").textContent=paired?"Feature pair":"Feature";
  el("coverage").textContent=(group.value==="0"?"":selected.count+" in group · ")+
    sample+" of "+globalData.total+" queries analyzed · Compared with "+globalData.reference;
  el("global-note").textContent=paired?
    "Joint change beyond the two separate replacements with reference values. This measures model behavior.":
    "Ranked by mean absolute contribution. Opposing contributions can cancel in the signed mean.";
  body.replaceChildren();
  for(const item of values){
    const tr=body.insertRow();
    tr.insertCell().textContent=item.name;
    const magnitude=node("div","","magnitude");
    const bar=node("i","");
    bar.style.setProperty("--level",100*item.magnitude/(values[0].magnitude || 1)+"%");
    bar.setAttribute("aria-hidden","true");
    magnitude.append(bar,node("span",unit(item.magnitude)));
    tr.insertCell().append(magnitude);
    const signed=tr.insertCell();
    signed.textContent=delta(item.mean);
    signed.className=tone(item.mean);
    tr.insertCell().textContent=delta(item.low)+" to "+delta(item.high);
    tr.insertCell().textContent=(item.positive*100).toFixed(0)+"%";
    const headers=body.closest("table").tHead.rows[0].cells;
    for(let i=1;i<tr.cells.length;i++) tr.cells[i].dataset.label=headers[i].textContent;
  }
}
if(globalData){
  options(group,globalData.groups.map((item,i)=>[i,item.name+" ("+item.count+")"]));
  group.hidden=globalData.groups.length===1;
  measure.hidden=!globalData.groups[0].pairs.length;
  measure.onchange=group.onchange=()=>{summarizeGroup();save();};
}
el("reset").hidden=group.hidden && measure.hidden;
function readState(){return {group:group.value,measure:measure.value};}
function restore(state={}){
  group.value=globalData.groups[state.group]?state.group:0;
  measure.value=!measure.hidden && state.measure==="pairs"?"pairs":"features";
  summarizeGroup();
}
