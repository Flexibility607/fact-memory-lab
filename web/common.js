"use strict";
const labHost=document.getElementById("fact-lab");
const isFile=document.body.classList.contains("lab-file");
const $=id=>labHost.querySelector("#"+CSS.escape(id));
const all=sel=>[...labHost.querySelectorAll(sel)];
const darkMedia=window.matchMedia("(prefers-color-scheme: dark)");
const inDarkMode=()=>isFile?darkMedia.matches:document.documentElement.classList.contains("dark");
const db=JSON.parse($("experiment").textContent);
const round=(n,d=1)=>n.toFixed(d);
const num=n=>Number(n).toLocaleString("en-US",{maximumFractionDigits:4});
const pct=(n,d=1)=>(100*n).toFixed(d)+"%";
const colors={raw:"#c14e25",aligned:"#1164ad",wrong:"#69768b",teal:"#08776e",ink:"#213e54"};
const names={raw:"原始编号",aligned:"规则对齐",wrong:"错误规则"};
const modes=["raw","aligned","wrong"],splits=["seen","held","unseen"];
const splitName={seen:"训练原题",held:"同一事实的新问法",unseen:"全新事实"};
const cases={seen:1024,held:256,unseen:1280};
const state={encoding:{split:"seen"},load:{q:8192,origin:"both"},theory:{c:10,view:"all",table:"2"},live:{split:"seen"}};
const charts={}, options={}, csvData={};
let current="";
const plotWidth=()=>$(current+"-plot")?.clientWidth||labHost.clientWidth;
const narrow=()=>plotWidth()<=445;
const fmtUnit=(p)=>p===null?"未达标":num(p);
function table(header,rows,cls=""){
  const line=(t,a)=>"<tr>"+a.map(x=>`<${t}>${x}</${t}>`).join("")+"</tr>";
  return `<table class="${cls}"><thead>${line("th",header)}</thead><tbody>${rows.map(r=>line("td",r)).join("")}</tbody></table>`;
}
function statRow(mark, main, mini, cls="") {
  return `<div class="stat"><span class="${cls}">${mark}<small>${mini}</small></span><b class="${cls} ${main==="未达标"?"na":""}">${main}</b></div>`;
}
function take(id,body,text="",href="",cmd="") {
  const link=!text?"":href?`<a class="btn" href="${href}">${text}@@ArrowRight@@</a>`:`<button class="btn" data-jump="${cmd}">${text}@@ArrowRight@@</button>`;
  $(id+"-take").innerHTML=`@@Activity@@<div class="body">${body}</div>${link}`;
}
function chooseButtons(id, val) {
  for(const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed",String(b.dataset.val===String(val)));
}
function tabs(id,obj,key,cb,cast=String) {
  chooseButtons(id,obj[key]);
  $(id).addEventListener("click",e=>{
    const b=e.target.closest("button[data-val]");
    if(!b)return;
    obj[key]=cast(b.dataset.val);
    chooseButtons(id,obj[key]);
    cb();
  });
}
function download(content,filename,type) {
  const u=URL.createObjectURL(new Blob([content],{type}));
  const anchor=document.createElement("a");
  anchor.href=u;anchor.download=filename;
  document.body.appendChild(anchor);anchor.click();anchor.remove();
  setTimeout(()=>URL.revokeObjectURL(u),5000);
}
function exportRows(rows,file) {
  if(!rows||rows.length<2)return;
  const quote=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  download("\ufeff"+rows.map(a=>a.map(quote).join(",")).join("\r\n")+"\r\n",file+".csv","text/csv;charset=utf-8");
}
function headTip(title,extra=""){
  return `<div class="tiphead"><span>${title}</span><span>${extra}</span></div>`;
}
function rowTip(label,value,color,extra="") {
  if(inDarkMode())color=nightColors[color]||color;
  return `<div class="tiprow"><span style="color:${color}">${label}</span><strong class="tipval">${value}</strong>${extra?`<small>${extra}</small>`:""}</div>`;
}
const font='"Segoe UI","Microsoft YaHei UI","PingFang SC",sans-serif';
function axis(name,type="value") {
  const x={type,name,nameTextStyle:{fontFamily:font,color:"#436074",fontSize:narrow()?12:13,fontWeight:500},
    axisLine:{show:true,lineStyle:{color:"#b9cbd6"}},axisTick:{show:false},axisLabel:{fontFamily:font,fontSize:narrow()?11:12.5,color:"#516676",hideOverlap:true,margin:10},
    splitLine:{show:false},nameLocation:"middle",nameGap:32,boundaryGap:false};
  if(type==="log") x.logBase=2;
  return x;
}
function base(x,yName="平均正确率",legendHeight=1) {
  const mob=narrow(),y=axis(yName);
  y.axisLine.show=false;
  y.splitLine={show:true,lineStyle:{type:"dashed",color:"#dbe4eb"}};
  y.nameLocation="end";y.nameGap=12;y.nameTextStyle.align="left";
  y.nameTextStyle.padding=[0,0,0,mob?-31:-39];
  y.min=0;y.max=100;y.interval=20;y.axisLabel.formatter="{value}%";
  const top=(mob?64:68)+(legendHeight-1)*23;
  return {
    animation:false,backgroundColor:"transparent",textStyle:{fontFamily:font,color:colors.ink},
    grid:{left:mob?44:54,right:mob?20:26,bottom:mob?52:53,top},
    legend:{top:0,left:"center",itemGap:mob?12:23,itemWidth:mob?18:26,itemHeight:10,selectedMode:false,
      textStyle:{fontFamily:font,fontSize:mob?11.5:13.5,color:"#284256"},padding:[2,0]},
    xAxis:x,yAxis:y,
    tooltip:{trigger:"axis",confine:true,transitionDuration:0,backgroundColor:"rgba(255,255,255,.98)",
      borderColor:"#cfdae2",padding:mob?8:12,textStyle:{fontFamily:font,fontSize:13,color:colors.ink},
      extraCssText:"box-shadow:0 6px 24px #15324d17;border-radius:9px;line-height:1.8",
      axisPointer:{type:"line",snap:true,lineStyle:{color:"#808e9b",type:"dashed"}}},
    series:[]};
}
function curve(name,color,data,symbol="circle",dashed=false) {
  return {name,type:"line",data,smooth:false,symbol,showSymbol:true,
    symbolSize:narrow()?5.6:7,clip:true,emphasis:{focus:"none",scale:1.45},
    lineStyle:{color,width:dashed?2:2.7,type:dashed?"dashed":"solid"},
    itemStyle:{color,borderColor:"#fff",borderWidth:1},z:dashed?2:3};
}
function rule(axis,value,text,color="#537467") {
  return {silent:true,animation:false,symbol:["none","none"],z:1,
    lineStyle:{color,type:"dashed",width:1.35},
    label:{show:!!text,formatter:text,fontFamily:font,fontWeight:600,color,backgroundColor:"#fff",padding:[2,4],fontSize:11.5,
      position:axis==="yAxis"?(value>88?"insideEndBottom":"insideEndTop"):(value>0?"insideEndBottom":"insideEndTop")},
    data:[{[axis]:value}]};
}
// Preserve the original print palette for standalone white-background SVGs.
const nightColors={
  "#213e54":"#e2eaf5","#436074":"#ccdae9","#516676":"#c6cfda","#284256":"#dce5f2",
  "#b9cbd6":"#66788b","#dbe4eb":"#435267","#808e9b":"#a2b7c8","#537467":"#acd7c5",
  "#fff":"#202832","#cfdae2":"#536478","rgba(255,255,255,.98)":"rgba(31,39,50,.98)",
  "#c14e25":"#ffab84","#1164ad":"#74bdff","#69768b":"#bbc4d6","#08776e":"#6ddccb"
};
function darkChart(value) {
  if(typeof value==="string")return Object.hasOwn(nightColors,value)?nightColors[value]:value;
  if(Array.isArray(value))return value.map(darkChart);
  if(value&&typeof value==="object")return Object.fromEntries(Object.entries(value).map(([k,v])=>[k,darkChart(v)]));
  return value;
}
function draw(id,option) {
  options[id]=option;
  if(current!==id)return;
  const el=$(id+"-plot");
  if(!charts[id]) charts[id]=echarts.init(el,null,{renderer:"svg"});
  const chart=charts[id];
  if(chart.getWidth()!==el.clientWidth||chart.getHeight()!==el.clientHeight)chart.resize();
  chart.setOption(inDarkMode()?darkChart(option):option,true);
}
function savePlot(id) {
  const spec=options[id];
  if(!spec||!spec.series.length)return;
  const el=document.createElement("div");
  el.style.cssText="width:1120px;height:570px;position:absolute;left:-9999px;top:0";
  document.body.appendChild(el);
  const ch=echarts.init(el,null,{renderer:"svg"});
  const out={...spec,backgroundColor:"#fff",tooltip:{show:false},
    legend:{...spec.legend,top:15,textStyle:{...spec.legend.textStyle,fontSize:18}},
    grid:{left:80,top:96,bottom:76,right:52}};
  for(const name of ["xAxis","yAxis"]){
    const a=spec[name];out[name]={...a,nameGap:name==="xAxis"?43:18,
      nameTextStyle:{...a.nameTextStyle,fontSize:17},
      axisLabel:{...a.axisLabel,fontSize:16}};
  }
  ch.setOption(out,true);
  // Inline style values can include quoted font names. A real XML serializer
  // escapes the attribute delimiters, including in a standalone SVG file.
  const copy=el.querySelector("svg").cloneNode(true);
  copy.removeAttribute("style");
  copy.setAttribute("viewBox","0 0 1120 570");
  const svg=new XMLSerializer().serializeToString(copy);
  ch.dispose();el.remove();
  download(svg,"information-"+id+".svg","image/svg+xml;charset=utf-8");
}
