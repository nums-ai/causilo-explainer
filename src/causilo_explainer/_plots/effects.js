const {baseline} = data;
el("pp").hidden=!probability;
const ranked = [...data.features].sort((a,b) => Math.abs(b.contribution)-Math.abs(a.contribution));
if (baseline !== null) {
  if (data.reference) {
    const r=data.reference;
    const count = r.size>1 ? " ("+r.size+(r.size<r.population_size?" of "+r.population_size:"")+")" : "";
    el("reference-name").textContent="Baseline · "+r.label+count;
  }
  el("reference").parentElement.hidden = el("gap").parentElement.hidden = false;
  el("reference").textContent = format(baseline);
  el("gap").textContent = delta(prediction-baseline);
  el("gap").classList.add(tone(prediction-baseline)||"flat");
}
bars("contributions", ranked, f=>f.contribution, f=>f.label, f=>"Original "+label(f.current), ()=>false);
el("reset").hidden=true;
function readState(){return {};}
function restore(){}
