const query=el("query");
function compare(){
  const item=data.comparison;
  if(!item) return;
  const i=Number(query.value);
  const body=el("values");
  body.replaceChildren();
  function add(name,mean,score){
    const tr=body.insertRow();
    tr.insertCell().textContent=name;
    if(many) tr.insertCell().textContent=mean;
    tr.insertCell().textContent=score;
  }
  add("Original",format(prediction),format(data.originals[i]));
  const cell=(n,b)=>format(n)+" ("+delta(n-b)+")";
  item.settings.forEach((name,j)=>add(name,cell(item.average[j],prediction),cell(item.scores[i][j],data.originals[i])));
}
  options(query,data.rowLabels.map((name,i)=>[i,"Row "+i+" · "+name]));
  query.hidden=el("mean").hidden=!many;
el("reset").hidden=!many;
query.onchange=()=>{compare();save();};
function readState(){return {query:query.value};}
function restore(state={}){
  query.value=data.rowLabels[state.query]!==undefined?state.query:0;
  compare();
}
