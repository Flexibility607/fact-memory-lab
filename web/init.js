const renderers={encoding:renderEncoding,load:renderLoad,theory:renderTheory,live:renderLive};
const lifetime=new AbortController();
const listen=(target,name,fn)=>target.addEventListener(name,fn,{signal:lifetime.signal});
function topOfLab() {
  if(document.fullscreenElement===labHost)labHost.scrollTop=0;
  else if(isFile)window.scrollTo(0,0);
  else labHost.scrollIntoView({block:"start",behavior:"instant"});
}
function navigate(scroll) {
  const id=location.hash.slice(1);
  current=Object.hasOwn(renderers,id)?id:"encoding";
  for(const el of all(".pane"))el.hidden=el.id!==current;
  for(const a of all("nav a")){
    if(a.hash==="#"+current)a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  renderers[current]();
  if(scroll)topOfLab();
  requestAnimationFrame(()=>charts[current]?.resize());
}
function reset(id) {
  if(id==="encoding"){
    state.encoding.split="seen";$("arch").value="mlp";$("target").value=95;$("steps").value=500;
  } else if(id==="theory"){
    Object.assign(state.theory,{c:10,view:"all",table:"2"});
    $("budget").value="160";$("m").value="250";renderPaperTable();
  } else if(id==="load"){
    Object.assign(state.load,{q:8192,origin:"both"});
  } else {
    state.live.split="seen";
    liveIDs.forEach((name,i)=>$(name).value=[3407,37,16,250][i]);
    resetLive();return;
  }
  renderers[id]();
}
for(const id of ["back","offline","read-report"])$(id).hidden=isFile;
for(let j=0;j<10;j++)$("form").add(new Option(j+(heldForms.includes(j)?" · 留出":" · 训练"),j));
$("form").value="3";
for(const id of ["arch","steps"])$(id).addEventListener("change",renderEncoding);
$("target").addEventListener("input",renderEncoding);
tabs("split",state.encoding,"split",renderEncoding);
tabs("view",state.theory,"view",renderTheory);
tabs("closure",state.theory,"c",renderTheory,Number);
tabs("table-choice",state.theory,"table",renderPaperTable);
for(const id of ["m","budget"])$(id).addEventListener("input",renderTheory);
tabs("origin",state.load,"origin",renderLoad);
tabs("quantity",state.load,"q",renderLoad,Number);
tabs("live-split",state.live,"split",()=>{$("swap").checked=false;renderLive();});
for(const id of liveIDs)$(id).addEventListener("change",resetLive);
$("start").addEventListener("click",startLive);
$("swap").addEventListener("change",renderLive);
$("lesson").addEventListener("click",()=>{
  if(running)return;
  liveIDs.forEach((name,i)=>$(name).value=[3407,37,96,500][i]);
  state.live.split="held";
  startLive();
  $("entity").value="0";
});
for(const id of ["entity","form","pool"])$(id).addEventListener("change",showQuestion);
$("next-error").addEventListener("click",findExample);
for(const el of all("[data-reset]"))el.addEventListener("click",()=>reset(el.dataset.reset));
for(const el of all("[data-save]"))el.addEventListener("click",()=>savePlot(el.dataset.save));
for(const el of all("[data-csv]"))el.addEventListener("click",()=>exportRows(csvData[el.dataset.csv],"fact-memory-"+el.dataset.csv));
labHost.addEventListener("click",e=>{
  const a=e.target.closest('a[href^="#"]');
  if(a&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey&&Object.hasOwn(renderers,a.hash.slice(1))){
    e.preventDefault();
    if(location.hash!==a.hash)history.pushState(history.state,"",a.hash);
    navigate(true);
    return;
  }
  const jump=e.target.closest("[data-jump]")?.dataset.jump;
  if(!jump)return;
  if(jump==="sample")$("query").scrollIntoView({block:"center"});
  else{state.encoding.split=jump;renderEncoding();if(narrow())topOfLab();}
});
listen(window,"hashchange",()=>navigate(true));
if(!document.fullscreenEnabled)$("full").hidden=true;
$("full").addEventListener("click",async()=>{
  try{if(document.fullscreenElement)await document.exitFullscreen();else await labHost.requestFullscreen();}
  catch{$("full").title="可用浏览器全屏快捷键 F11";}
});
listen(document,"fullscreenchange",()=>{
  const active=document.fullscreenElement===labHost;
  $("full").innerHTML=active?'@@Minimize@@<span>退出全屏</span>':'@@Maximize@@<span>全屏</span>';
  $("full").title=active?"退出全屏":"切换全屏演示";
  $("full").setAttribute("aria-label",$("full").title);
  topOfLab();
  refreshLayout();
});
let resizeTimer;
function refreshLayout(){
  clearTimeout(resizeTimer);
  resizeTimer=setTimeout(()=>{if(labHost.isConnected)renderers[current]();},90);
}
listen(window,"resize",refreshLayout);
listen(darkMedia,"change",refreshLayout);
const themeObserver=new MutationObserver(refreshLayout);
themeObserver.observe(document.documentElement,{attributes:true,attributeFilter:["class"]});
const observer=new ResizeObserver(()=>{
  const chart=charts[current],el=$(current+"-plot");
  if(chart&&el.clientWidth>0&&(chart.getWidth()!==el.clientWidth||chart.getHeight()!==el.clientHeight)){
    requestAnimationFrame(()=>{if(!chart.isDisposed())chart.resize();});
  }
});
for(const el of all(".chart"))observer.observe(el);
listen(document,"keydown",e=>{
  if(e.defaultPrevented||e.ctrlKey||e.metaKey||e.altKey||e.target.isContentEditable||/^(INPUT|BUTTON|SELECT|TEXTAREA|SUMMARY)$/.test(e.target.tagName))return;
  const pages=["theory","load","encoding","live"];
  if(/^[1-4]$/.test(e.key))location.hash=pages[+e.key-1];
});
// Fuwari can replace main content without unloading this document.
const cleanup=new MutationObserver(()=>{
  if(labHost.isConnected)return;
  cleanup.disconnect();themeObserver.disconnect();observer.disconnect();
  clearTimeout(resizeTimer);lifetime.abort();abortLive();
  for(const chart of Object.values(charts))chart.dispose();
});
cleanup.observe(document.body,{childList:true,subtree:true});
codecControls();robustness();renderPaperTable();navigate(false);
if(Object.hasOwn(renderers,location.hash.slice(1))) {
  requestAnimationFrame(topOfLab);
  listen(window,"load",()=>requestAnimationFrame(topOfLab));
}
