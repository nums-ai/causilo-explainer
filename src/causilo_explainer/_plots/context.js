const {removals} = data;
let row;
function selectRow(id) {
  const r = removals.find(x=>x.row===id) || removals[0];
  if (!r) return;
  row=r.row;
  press("context-plot",removals.indexOf(r));
  if (r.error) el("context-summary").textContent=r.error;
  else {
    const cutoff=coverage?.threshold;
    const crossed=cutoff!=null && ((r.prediction>=cutoff)!==(prediction>=cutoff));
    summary("context-summary",r.prediction,"Without row "+r.row+(crossed?" · crossed "+format(cutoff):""));
  }
}
const coverage = data.contextCoverage;
if (coverage) {
  const {checked, total, ranked, invalid, groups, invalidGroups} = coverage;
  const lines = [checked + " of " + total + " rows checked individually."];
  const panel=el("sensitivity");
  if(coverage.range){
    const [low,high]=coverage.range;
    const range=low===high?format(low):format(low)+" – "+format(high);
    const impact=probability?(coverage.largestChange*100).toFixed(2)+" pp":format(coverage.largestChange);
    for(const [title,value] of [["Score after removal",range],["Largest shift",impact]]){
      const metric=node("div","");
      metric.append(node("small",title),node("b",value));
      panel.append(metric);
    }
    if(coverage.threshold!=null) lines.push(coverage.crossings+" of "+(checked-invalid)+" valid removals crossed "+format(coverage.threshold)+".");
  } else lines.push("No valid removal scores.");
  if(coverage.method==="sample") lines.push("Random sample.");
  if (ranked) lines.push(checked < total ? "Largest changes among checked rows only." : "Ranked by absolute change.");
  if (groups) lines.push(groups + " groups tested" + (invalidGroups ? " ("+invalidGroups+" failed)" : "") + ".");
  if (invalid) lines.push(invalid + " individual checks failed.");
  el("context-note").textContent = lines.join(" ");
}
if (removals.length) bars("context-plot",removals,r=>r.change,r=>"Row "+r.row,
  r=>r.error?"Invalid subset":"After removal "+format(r.prediction),()=>true,r=>selectRow(r.row));
function readState(){return {row};}
function restore(state={}){selectRow(state.row);}
