const f=data.features[0], value=el("value"), slider=el("slider");
el("feature").textContent=f.label;
  options(value,f.curve.map((p,i)=>[i,label(p.value)+(p.value===f.current?" (current)":"")]));
  slider.max=f.curve.length-1;
  slider.disabled=f.curve.length<2;
function selectPoint(i) {
  value.value=slider.value=i;
  slider.setAttribute("aria-valuetext",label(f.curve[i].value));
  if (f.current===f.curve[i].value && Math.abs(f.curve[i].change)<1e-8) {
    el("curve-summary").replaceChildren(node("small","Original prediction"),node("b",format(prediction)));
  } else {
    summary("curve-summary",f.curve[i].prediction,f.label+" "+label(f.current)+" → "+label(f.curve[i].value));
  }
  draw();
}
// Plot only evaluated points. Spacing follows numeric values or category order.
function draw() {
  if (!f) return;
  const host=el("curve"), w=Math.max(240,host.clientWidth);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 "+w+" 165");
  svg.setAttribute("role","img");
  svg.setAttribute("aria-label","Prediction by "+f.label+". "+f.curve.map(p=>label(p.value)+" gives "+format(p.prediction)).join(", "));
  function mark(tag, attrs, text) {
    const m=document.createElementNS(svg.namespaceURI,tag);
    for (const [k,v] of Object.entries(attrs)) m.setAttribute(k,v);
    if (text!==undefined) m.textContent=text;
    svg.append(m);
    return m;
  }
  const points=f.curve, numeric=points.every(p=>typeof p.value==="number");
  const xs=points.map((p,i)=>numeric?p.value:i), ys=points.map(p=>p.prediction);
  const x0=Math.min(...xs), x1=Math.max(...xs);
  const min=Math.min(prediction,...ys), max=Math.max(prediction,...ys);
  const pad=(max-min || Math.abs(max) || 1)*.17;
  const lo=probability?Math.max(0,min-pad):min-pad, hi=probability?Math.min(1,max+pad):max+pad;
  const x=i=>x1===x0?w/2:62+(w-89)*(xs[i]-x0)/(x1-x0);
  const y=n=>135-120*(n-lo)/(hi-lo);
  for(let j=0;j<=2;j++){
    const n=lo+j*(hi-lo)/2;
    mark("line",{x1:57,x2:w-18,y1:y(n),y2:y(n),stroke:"var(--line)","stroke-dasharray":"4 3"});
    mark("text",{x:50,y:y(n)+4,"text-anchor":"end",class:"axis"},probability?(100*n).toFixed(1)+"%":format(n));
  }

  const order=xs.map((_,i)=>i).sort((a,b)=>xs[a]-xs[b]);
  if(numeric) mark("polyline",{points:order.map(i=>[x(i),y(ys[i])].join(",")).join(" "),
    stroke:"var(--accent)","stroke-width":2.4,fill:"none"});
  let last=-Infinity;
  for(const i of order){
    const p=points[i], active=i===Number(value.value);
    if(x(i)-last>48){
      const text=label(p.value);
      mark("text",{x:x(i),y:157,"text-anchor":"middle",class:"axis"},text.length>7?text.slice(0,6)+"…":text);
      last=x(i);
    }
    if(p.value===f.current && !active)
      mark("circle",{cx:x(i),cy:y(ys[i]),r:8,fill:"none",stroke:"var(--muted)","stroke-dasharray":"3 2"});
    if(active) mark("circle",{cx:x(i),cy:y(ys[i]),r:15,fill:"var(--accent)",opacity:.12});
    const dot=mark("circle",{cx:x(i),cy:y(ys[i]),r:active?6:4,fill:active?"var(--accent)":"var(--paper)",
      stroke:"var(--accent)","stroke-width":2,class:"point"});
    const tip=document.createElementNS(svg.namespaceURI,"title");
    tip.textContent=label(p.value)+" · "+format(ys[i]);
    const hit=mark("circle",{cx:x(i),cy:y(ys[i]),r:12,fill:"transparent",class:"point"});
    hit.append(tip);
    hit.onclick=dot.onclick=()=>{selectPoint(i);save();};
  }
  host.replaceChildren(svg);
}
  slider.oninput=()=>{selectPoint(slider.value);save();};
  value.onchange=()=>{selectPoint(value.value);save();};
  new ResizeObserver(draw).observe(el("curve"));
function readState(){return {value:f.curve[value.value]?.value};}
function restore(state={}){
  const selected=state.value===undefined ? f.current : state.value;
  selectPoint(Math.max(0, f.curve.findIndex(p=>p.value===selected)));
}
