const {search}=data, threshold=el("threshold");
let target;
function changeLabel(item) {
  return item.changes.map(c=>c.label+" → "+label(c.value)).join(", ") || "Original input";
}
function filter() {
  if(!search) return;
  const meets=n=>search.direction==="at_most"?n<=target:n>=target;
  const original=search.originalValid!==false && meets(prediction);
  let matches=original?[{prediction,changes:[],distance:0,cost:0}]:
    search.evaluated.filter(c=>meets(c.prediction));
  if(search.diverse){
    const seen=new Set(), first=[], rest=[];
    for(const item of matches){
      const key=item.changes.map(c=>c.feature).sort().join(",");
      (seen.has(key)?rest:first).push(item);
      seen.add(key);
    }
    matches=first.concat(rest);
  }
  matches=matches.slice(0,search.limit);
  const status = original ? "Original input meets the target" :
    matches.length ? "Showing "+matches.length+(matches.length===1?" match":" matches") :
    "No evaluated edit meets the target";
  el("target").textContent=status+" · "+search.examined+(search.examined===1?" edit":" edits")+" evaluated"+
    (search.rejected?" · "+search.rejected+" rejected by rules":"")+
    (search.complete?"":" · search budget reached");
  el("target").classList.remove("down");
  const body=el("candidates");
  body.closest(".scroll").hidden=!matches.length;
  body.replaceChildren();
  for(const c of matches){
    const tr=body.insertRow(), cell=tr.insertCell();
    cell.textContent=changeLabel(c);
    tr.insertCell().textContent=format(c.prediction);
    const change=tr.insertCell();
    change.textContent=delta(c.prediction-prediction);
    change.className=tone(c.prediction-prediction);
    tr.insertCell().textContent=(search.weighted?c.cost:c.distance).toFixed(2);
  }
}
if(search){
  if(search.weighted) el("cost").textContent="Cost";
  el("ranking").textContent=(search.weighted?"Ranked by weighted cost. ":"Ranked by fewest edits, then normalized distance. ")+
    (search.diverse?"Distinct feature sets appear first. ":"")+"The target filters previously evaluated inputs.";
  el("direction").textContent=search.direction==="at_most"?"Target ≤ ":"Target ≥ ";
  if(probability){ threshold.min=0; threshold.max=100; el("unit").textContent=" %"; }
  threshold.disabled=!search.evaluated.length;
  threshold.oninput=()=>{
    if(!threshold.validity.valid || !Number.isFinite(threshold.valueAsNumber)) {
      el("target").textContent = probability ? "Enter a percentage from 0 to 100." : "Enter a numeric target.";
      el("target").classList.add("down");
      el("candidates").closest(".scroll").hidden=true;
      return;
    }
    target=threshold.valueAsNumber/scale;
    filter();save();
  };
}
el("reset").hidden=!search.evaluated.length;
function readState(){return {target};}
function restore(state={}){
  target=Number.isFinite(state.target) && (!probability || (state.target>=0 && state.target<=1))
    && search.evaluated.length?state.target:search.target;
  threshold.value=Number((target*scale).toPrecision(12));
  filter();
}
