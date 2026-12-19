/* Independent browser computation. Use continuous limits at D=0 and 0.9. */
function rate10(d) {
  if(d<=0)return Math.log2(10);
  if(d>=.9)return 0;
  return Math.log2(10)+d*Math.log2(d/9)+(1-d)*Math.log2(1-d);
}
function inverse10(r) {
  if(r<=0)return .9;
  if(r>=Math.log2(10))return 0;
  let l=0,h=.9;
  for(let i=0;i<62;++i){
    const d=(l+h)*.5;
    if(rate10(d)>r) l=d; else h=d;
  }
  return (l+h)/2;
}
function point(m,b,c) {
  const d=m?inverse10(b/m):0,q=m*c/5000;
  return {rate:m?b/m:0,seen:d,coverage:(1-m/5000)*.9,
      selective:(1-Math.min(m,Math.floor(b/Math.log2(10)))/5000)*.9,
      all:m/5000*d+(1-m/5000)*.9,structured:q*d+(1-q)*.9,context:d,covered:m*c,
      missing:(1-q)*.9,compression:q*d};
}
const fieldNames={rate:"每条比特数",seen:"已见错误率",coverage:"仅未覆盖",selective:"选择性无损存储",all:"独立题总错误率",structured:"共享题总错误率",context:"上下文条件错误率",covered:"已覆盖题数"};
function recompute() {
  const cells=[];
  for(const row of db.provenance) {
    const predicted=point(+row.M,+row.B,+row.c);
    for(const [name,title] of Object.entries(fieldNames)){
      if(row[name]==="")continue;
      const ref=row[name],d=(ref.split(".")[1]||"").length;
      const result=predicted[name],scale=10**d;
      const check=(Math.round((result+1e-13)*scale)/scale).toFixed(d)===ref;
      cells.push({...row,field:name,title,result,ref,check});
    }
  }
  const matches=cells.filter(c=>c.check).length;
  const n=cells.filter(c=>!["covered","rate"].includes(c.field)).length;
  $("repro-count").innerHTML=`浏览器按原式重新计算，<b>${matches}/${cells.length} 项</b>按原表精度一致。含 ${n} 个错误率数值以及码率、覆盖题数，跨表有重复。误差列表示舍入前的绝对差。表 7 给出上下文中已见事实的条件错误率。`;
  csvData.theory=[["table","M","B","c","field","reference","calculated","abs_diff","rounded_match"],
    ...cells.map(v=>[v.table,v.M,v.B,v.c,v.field,v.ref,v.result,Math.abs(v.result-v.ref),+v.check])];
  return cells;
}
function renderPaperTable(){
  const cells=recompute().filter(c=>c.table===state.theory.table);
  $("paper-data").innerHTML=table(["指标","M","B","c","原文","复算","绝对差","核对"],cells.map(v=>
    [v.title,num(v.M),v.B,v.c,v.ref,v.result.toFixed(7),Math.abs(v.result-v.ref).toFixed(7),v.check?"一致":"有差异"]));
}
function renderTheory() {
  const {c,view}=state.theory,b=+$("budget").value;
  const max=5000/c;
  $("m").max=max;
  const m=+$("m").value,p=point(m,b,c);
  $("m-out").value=num(m);
  $("budget-out").value=num(b)+" bit";
  $("theory-stats").innerHTML=
     statRow("每条事实预算",round(p.rate,3),"bit / 事实")+
     statRow("已见错误率下界",pct(p.seen,2),"δ*(B/M)","wrong")+
     statRow("总错误率下界",pct(p.structured,2),`覆盖 ${num(p.covered)} / 5,000 题`,"aligned");
  $("theory-foot").textContent=`为保证 cM ≤ 5,000，当前 M 的上限为 ${num(max)}。`;
  const x=axis(view==="rd"?"已见事实错误率 D":"观察到的独立事实数 M");
  const o=base(x,view==="rd"?"R₁₀(D)（bit / 事实）":"错误率",1);
  if(view==="rd") {
    x.min=0;x.max=90;x.interval=narrow()?30:15;x.axisLabel.formatter="{value}%";
    o.yAxis.max=3.5;o.yAxis.interval=.5;o.yAxis.axisLabel.formatter="{value}";
    const ds=[...new Set([...Array.from({length:181},(_,i)=>i/200),p.seen])].sort((a,b)=>a-b);
    const line=curve("十元率失真函数",colors.aligned,ds.map(d=>[100*d,rate10(d)]));
    line.showSymbol=false;
    const dot=curve("当前下界",colors.raw,[[100*p.seen,rate10(p.seen)]]);
    dot.symbolSize=13;dot.clip=false;dot.z=8;
    dot.markLine=rule("xAxis",p.seen*100,"",colors.raw);
    o.series=[line,dot];
    o.tooltip.formatter=items=>{
      const v=items[0].value;
      return headTip("已见错误率",round(v[0],3)+"%")+rowTip("每条至少",round(v[1],4)+" bit",colors.aligned);
    };
    $("theory-note").textContent=`D 越小，要求的码率越高。十选一独立等概答案的无损端点是 log₂10 ≈ 3.322 bit。${p.rate>=Math.log2(10)?"当前预算超过该端点，下界取 0。":""}`;
  }else {
    x.min=0;x.max=max;x.interval=max/(narrow()?4:5);x.axisLabel.formatter=v=>num(v);
    const ms=[...new Set([...Array.from({length:251},(_,i)=>Math.round(max*i/250)),m])].sort((a,b)=>a-b);
    const values=ms.map(x=>point(x,b,c));
    const spec=view==="all"?[["all","每题独立",colors.raw,"circle",true],
       ["structured","每条支持 "+c+" 题",colors.aligned,"diamond",false]]:
       [["missing","未覆盖",colors.raw,"circle",true],["compression","已见压缩",colors.teal,"triangle",true],["structured","合计",colors.aligned,"diamond",false]];
    o.series=spec.map(([field,name,col,shape,dashed])=>{
      const line=curve(name,col,ms.map((z,i)=>[z,100*values[i][field]]),shape,dashed);
      line.showSymbol=false;line.symbolSize=7;line.lineStyle.width=dashed?2.4:3;
      line.markPoint={silent:true,symbol:shape,symbolSize:11,label:{show:false},
         data:[{coord:[m,100*p[field]],itemStyle:{color:col,borderColor:"#fff",borderWidth:1.5}}]};
      return line;
    });
    o.series[0].markLine=rule("xAxis",m,"","#7591a6");
    o.tooltip.formatter=items=>{
      const i=items[0].dataIndex;
      return headTip("观察事实数 M",num(ms[i]))+spec.map(([k,n,c])=>rowTip(n,pct(values[i][k],3),c)).join("");
    };
    $("theory-note").textContent=view==="all"?
       `M = ${num(m)} 时，每题独立的总错误率下界为 ${pct(p.all,2)}，每条支持 ${c} 题时为 ${pct(p.structured,2)}。${c===1?"此时两条曲线重合。":""}`:
       `全体问题的错误率下界 = 未覆盖贡献 ${pct(p.missing,2)} + 已见压缩贡献 ${pct(p.compression,2)}。各项分别四舍五入。`;
  }
  draw("theory",o);
  take("theory",`每条事实支持 ${c} 道题，覆盖率为 <strong>${pct(p.covered/5000,2)}</strong>。公式给出理想条件下的错误率下界，训练网络的结果还受结构与优化影响。`,"比较网络实测","#load");
  chooseButtons("view",view);chooseButtons("closure",c);chooseButtons("table-choice",state.theory.table);
}
