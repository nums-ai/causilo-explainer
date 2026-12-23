const {scenarios}=data;
let scenario;
function changeLabel(item) {
  return item.changes.map(c=>c.label+" → "+label(c.value)).join(", ") || "Original input";
}
function selectScenario(i) {
  if(!scenarios.length) return;
  scenario=scenarios[i]?i:0;
  press("scenarios",scenario);
  summary("scenario-summary",scenarios[scenario].prediction,scenarios[scenario].name);
}

scenarios.forEach((s,i)=>{
  const button=node("button","","scenario");
  button.type="button";
  const change=s.prediction-prediction;
  const caption=node("span",s.name);
  caption.append(node("small",changeLabel(s)));
  button.append(caption,node("span",format(s.prediction)),
    node("span",delta(change),"pill "+tone(change)));
  button.onclick=()=>{
    selectScenario(i);
    save();
  };
  el("scenarios").append(button);
});
function readState(){return {scenario};}
function restore(state={}){selectScenario(state.scenario);}
