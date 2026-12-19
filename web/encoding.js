function renderEncoding() {
  const s=state.encoding;
  const arch=$("arch").value,mlp=arch==="mlp";
  for(const opt of $("steps").options)opt.disabled=!mlp&&![250,500].includes(Number(opt.value));
  if($("steps").selectedOptions[0].disabled)$("steps").value="500";
  const step=+$("steps").value,split=s.split,target=+$("target").value;
  const points=db.panels[arch+"-"+step];
  const seedCount=points[0].raw[split][4].length;
  const symbol=mlp?"h":"d";
  const success=(x)=>x[4].filter(k=>100*k>=target*cases[split]).length;
  const pass=(key)=>points.find(p=>100*p[key][split][0]>=target);
  const [raw,aligned,wrong]=modes.map(pass);
  $("target-out").value=target+"%";
  $("thresholds").innerHTML=modes.map(k=>{
    const point=pass(k);
    const best=Math.max(...points.map(p=>p[k][split][0]));
    return statRow(names[k],point?num(point.p):"未达标",point?
      `${symbol} = ${point.w}　${pct(point[k][split][0],2)}　${success(point[k][split])}/${seedCount} 次达标`:
      `最高平均正确率 ${pct(best,2)}`,k);
  }).join("");
  $("threshold-note").innerHTML=`在 ${points.length} 种规模中按均值首次达标。规则对齐另存 7 bit 的系数，未折算成网络参数。`;
  const x=axis("网络可训练参数量 P（对数刻度）","log");
  x.min=2**Math.floor(Math.log2(points[0].p)); x.max=2**Math.ceil(Math.log2(points.at(-1).p));
  x.axisLabel.formatter=v=>narrow()&&(Math.round(Math.log2(v))-Math.round(Math.log2(x.min)))%2===1?"":num(Math.round(v));
  x.axisLabel.hideOverlap=true;
  const o=base(x);
  const shapes=["circle","diamond","triangle"];
  o.series=modes.map((k,i)=>curve(names[k],colors[k],points.map(p=>[p.p,p[k][split][0]*100]),shapes[i],i===2));
  o.series[0].markLine=rule("yAxis",target,"目标 "+target+"%");
  o.tooltip.formatter=items=>{
    const p=points[items[0].dataIndex];
    return headTip(num(p.p)+" 个参数",symbol+" = "+p.w)+
      modes.map(k=>{const a=p[k][split];
        return rowTip(names[k],pct(a[0],2),colors[k],narrow()?success(a)+"/"+seedCount+" 次":`95% 区间 ${pct(a[2])}–${pct(a[3])}`);
      }).join("");
  };
  draw("encoding",o);
  const hint=narrow()? `达标参数量　原始编号 ${fmtUnit(raw?.p??null)}　对齐组 ${fmtUnit(aligned?.p??null)}` :
    (mlp?"P = 23h + 10，h 为隐藏层宽度。":"P = 8d² + 44d + 10，d 为向量维度。")+"悬停查看逐点区间。";
  $("enc-note").textContent=`${seedCount} 个配对种子取均值，每次评估 ${num(cases[split])} 题。${hint}`;
  if(split==="seen"){
    if(raw&&aligned) {
      const cut=100*(1-aligned.p/raw.p);
      const delta=cut>0?`规则对齐后，达标所需的网络参数减少约 <strong>${round(cut)}%</strong>。`:
        cut===0?"两组首次达标的规模相同。":`对齐组达标所需的网络参数增加约 ${round(-cut)}%。`;
      take("encoding",delta+"原题能答对，换一种问法还记得吗？","看新问法","","held");
    } else {
      take("encoding",`${aligned?"只有部分条件能达到当前目标。":"当前目标下，规则对齐组也没有达标。"}未达标只描述所测的模型范围。`,"看新问法","","held");
    }
  } else if(split==="held") {
    const p=points.find(v=>v.w===(mlp?96:48)),a=p.aligned.held[0],b=p.raw.held[0];
    take("encoding",`同为 <strong>${num(p.p)} 个参数</strong>，原始编号答对 ${pct(b,2)}，对齐后答对 <strong>${pct(a,2)}</strong>。这次只换问法，答案在训练中出现过。`,"换成全新事实","","unseen");
  } else {
    const p=points.find(v=>v.w===(mlp?96:48));
    take("encoding",`固定 ${num(p.p)} 个参数，原始编号为 ${pct(p.raw.unseen[0],2)}，规则对齐为 ${pct(p.aligned.unseen[0],2)}。新实体的答案独立抽取，<strong>随机猜测的期望正确率是 10%</strong>。`,"返回原题","","seen");
  }
  const namesHead=["参数量",mlp?"宽度 h":"维度 d",...modes.map(k=>names[k]+"（达标次数）")];
  $("enc-data").innerHTML=table(namesHead,points.map(p=>[num(p.p),p.w,...modes.map(k=>{
    const val=p[k][split];
    return `<span class="${k}">${pct(val[0],2)}</span>　${success(val)}/${seedCount}`;
  })]));
  const conservative=modes.slice(0,2).map(k=>points.find(p=>100*p[k][split][2]>=target)?.p??null);
  $("stats-method").innerHTML=`每列先在各随机种子内计分，再对 ${seedCount} 次训练取均值。每次独立达标的次数列在均值右侧。以种子为单位配对重采样 10,000 次，取均值分布的 2.5% 和 97.5% 分位数。若要求逐点区间下端也达到 ${target}%，原始编号和对齐组的结果分别为 <b>${fmtUnit(conservative[0])}</b>、<b>${fmtUnit(conservative[1])}</b>。该区间未做多重比较校正。`;
  $("info-bound").innerHTML=split==="unseen"?"新实体的答案与训练信息独立。增加用于存放旧答案的容量，不能提高对新随机答案的期望正确率。":
    `只考虑 128 条已见独立事实的答案，若要求期望正确率至少为 ${target}%，理论上至少应保留 <b>128 R₁₀(${(1-target/100).toFixed(2)}) ≈ ${round(128*rate10(1-target/100),2)} bit</b>。该下界在三组中相同，无法独自确定实际网络参数量。样本均值只用于估计期望。`;
  csvData.encoding=[["arch","step","split","mean_target","params","width","mode","seeds","mean","se","ci025","ci975","passes",
    ...db.seeds.slice(0,seedCount).map(v=>"correct_seed_"+v),"n_per_seed"],
    ...points.flatMap(p=>modes.map(k=>{
      const v=p[k][split];return [arch,step,split,target/100,p.p,p.w,k,seedCount,...v.slice(0,4),success(v),...v[4],cases[split]];
    }))];
  chooseButtons("split",split);
}
function robustness(){
  const checks = modes.map(k=>db.test.find(x=>x.mode===k&&x.mean>=.95));
  const d=db.paired.find(x=>x.arch==="mlp"&&x.width===96&&x.split==="held");
  const folds=db.folds.filter(x=>x.width===96);
  const rows=[...new Set(folds.map(f=>f.held_pair))].map(hold=>[hold.replace(","," 和 "),...modes.map(k=>pct(folds.find(f=>f.held_pair===hold&&f.mode===k).held,2))]);
  $("robust").innerHTML=`<p>以下固定单隐藏层网络、500 步和 95% 目标。主扫描外再用 40 个独立种子，补测宽度 10–13 与 60–68。原题平均正确率首次达标的规模如下。</p>`
    +`<div class="tablewrap">${table(["条件","宽度","参数量","平均正确率","达标次数"],checks.map(x=>[names[x.mode],x.width,num(x.params),pct(x.mean,3),x.runs_ge_95+"/40"]))}</div>`
    +`<p>主扫描没有取宽度 63。加密取点和更换种子均会影响门槛。没有据此断定任一中间规模一定失败。</p>
    <p>固定 2,218 个参数，轮换 5 对留出的问法，每对重新训练 20 次。表中只看未参与训练的问法。主划分下对齐组比原始编号高 <b>${round(100*d.delta,2)} 个百分点</b>，配对重采样 95% 区间为 ${round(100*d.ci025,2)} 至 ${round(100*d.ci975,2)} 个百分点。</p>`
    +`<div class="tablewrap">${table(["留出的问法",...modes.map(k=>names[k])],rows)}</div>`
    +`<p>在 ${db.keyCount} 个种子与划分组合里均找回生成系数，次优系数的经验条件熵至少为 ${round(db.gap,4)} bit。结论依赖合成编号的生成规则。真实语言里是否存在可识别的统一编号，需要另外检验。</p>`;
}
function renderLoad() {
  const s=state.load;
  const x=axis("题目数量 Q","category");
  x.data=db.load.map(p=>num(p.q));x.axisLabel.interval=0;x.boundaryGap=true;
  const both=s.origin==="both";
  const breakLegend=both&&plotWidth()<610;
  const o=base(x,"原题错误率",breakLegend?2:1);
  const seriesInfo=[];
  for(const paper of [false,true]) {
    if(!both && (paper!==(s.origin==="paper")))continue;
    for(const shared of [false,true]){
      const name=(paper?"论文":"本组")+(shared?"共享":"独立"),key=shared?"shared":"independent",c=shared?colors.aligned:colors.raw;
      const series=curve(name,c,db.load.map(v=>v[key][paper?2:0]*100),paper?(shared?"emptyDiamond":"emptyCircle"):(shared?"diamond":"circle"),paper);
      series.symbolSize=paper?8:9;
      o.series.push(series);seriesInfo.push({name,key,c,i:paper?2:0});
    }
  }
  if(breakLegend)o.legend.data=[seriesInfo[0].name,seriesInfo[1].name,"",seriesInfo[2].name,seriesInfo[3].name];
  const index=db.load.findIndex(v=>v.q===s.q);
  o.series[0].markLine=rule("xAxis",index,"","#7897af");
  o.tooltip.formatter=items=>{
    const v=db.load[items[0].dataIndex];
    return headTip(num(v.q)+" 道题","均值 ± 标准误")+
      seriesInfo.map(({name,key,c,i})=>rowTip(name,pct(v[key][i],2),c," ± "+pct(v[key][i+1],2))).join("");
  };
  draw("load",o);
  const v=db.load[index];
  const cells=(i)=>["independent","shared"].map(k=>`<strong class="${k==="shared"?"aligned":"raw"}">${pct(v[k][i],1)}</strong><small>± ${pct(v[k][i+1],2)}</small>`);
  $("load-stats").innerHTML=table(["条件","每题独立","共享答案"],[["事实数",num(v.q),num(v.facts)],["本组",...cells(0)],["论文",...cells(2)]],"load-mini")+`<p class="aside-note">表中列出均值 ± 标准误，均取 3 个种子。</p>`;
  const delta=v.independent[0]-v.shared[0];
  take("load",`${num(v.q)} 道题对应的独立事实从 ${num(v.q)} 条减至 ${num(v.facts)} 条。${delta===0?"两组训练题都已全部答对，未显示差距。":`本组原题错误率下降 <strong>${round(delta*100,2)} 个百分点</strong>。`}`,"固定事实再比较","#encoding");
  csvData.load=[["queries","facts","mode","our_error","our_se","paper_error","paper_se"],
    ...db.load.flatMap(v=>[[""+v.q,v.q,"independent",...v.independent],[v.q,v.facts,"shared",...v.shared]])];
  chooseButtons("quantity",s.q);chooseButtons("origin",s.origin);
}
