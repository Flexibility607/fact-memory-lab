const liveIDs=["live-seed","live-key","live-w","live-steps"];
const jsWorker=$("live-source").textContent;
const heldForms=[3,6], knownForms=[0,1,2,4,5,7,8,9];
let running=null,flag=0,historyLive=[],liveKey=null,failText="";
const countP=w=>w*23+10;
function getConfig(){
  const [seed,key,width,steps]=liveIDs.map(id=>+$(id).value);
  return {seed,key,width,steps,labels:db.labels[seed]};
}
function evenAddress(g) {
  return 2*g+(g.toString(2).split("1").length-1)%2;
}
function addressShift(j,key){return evenAddress((j*key)%128);}
const ratio=a=>a.ok/a.n;
const bits=u=>u.toString(2).padStart(8,"0");
const swapping=()=>state.live.split==="held"&&$("swap").checked;

function prepareLive(){
  const {labels,key,width}=getConfig(), e=evenAddress(23);
  if(charts.live){charts.live.dispose();delete charts.live;delete options.live;}
  const forms=[0,1,2,3];
  const view=forms.map(j=>{
    return [j,`<code>${bits(e^addressShift(j,key))}</code>`,j===3?"留出":"训练",j===3?"？":labels[e]];
  });
  $("live-plot").innerHTML=`<div class="idle">
    <div><h3>同一个实体的四种问法</h3>
    <p>实体 23 的答案固定，送进网络的地址随问法改变。</p></div>
    ${table(["问法 j","原始地址 u","用途","答案"],view)}
    <p>训练时只看 8 种问法。试着预测留出的第 3 号和第 6 号问法。</p></div>`;
  $("live-note").textContent=`两个网络各有 ${num(countP(width))} 个可训练参数。点击开始训练，观察正确率随步数变化。`;
}
function renderLive() {
  if(current!=="live")return;
  const conf=getConfig(),step=historyLive.at(-1),t=step?.t||0,done=!!step&&step.t===conf.steps;
  $("lesson").disabled=!!running;
  $("swap-box").hidden=!(done&&state.live.split==="held");
  const swapped=done&&swapping(),k=swapped?3:splits.indexOf(state.live.split);
  $("progress-value").max=conf.steps;
  $("progress-value").value=t;
  $("live-counter").textContent=t+" / "+num(conf.steps)+" 步";
  $("live-status").textContent=failText?"计算中断":running?"训练中":done?"已完成":step?"已停止":"尚未开始";
  $("start").innerHTML=running?'@@Square@@停止训练':step?'@@RotateCcw@@重新训练':'@@Play@@开始训练';
  for(const id of liveIDs)$(id).disabled=!!running;
  $("live-stats").innerHTML=table(["正确率","原始编号","规则对齐"],splits.map((s,i)=>[["训练原题",swapped?"交换后":"新问法","新实体"][i],
    ...[0,1].map(j=>step?`<span class="${j?"aligned":"raw"}">${pct(ratio(step.scores[j][swapped&&i===1?3:i]),1)}</span>`:"—")]));
  $("query").hidden=!done;
  labHost.querySelector('[data-save="live"]').disabled=!historyLive.length;
  if(!step)prepareLive();
  else {
    const x=axis("训练步数");
    x.min=0;x.max=conf.steps;x.interval=conf.steps/5;
    const o=base(x,swapped?"交换规则后的正确率":"正确率");
    o.series=modes.slice(0,2).map((m,j)=>curve(names[m],colors[m],historyLive.map(v=>[v.t,100*ratio(v.scores[j][k])]),j===0?"circle":"diamond"));
    o.series[0].markLine=rule("yAxis",95,"95%");
    o.tooltip.formatter=items=>{
      const h=historyLive[items[0].dataIndex];
      return headTip("训练步数",h.t)+modes.slice(0,2).map((m,j)=>{
        const v=h.scores[j][k];return rowTip(names[m],pct(ratio(v),2),colors[m],v.ok+"/"+v.n);
      }).join("");
    };
    if(!charts.live)$("live-plot").innerHTML="";
    draw("live",o);
    $("live-note").textContent=`${num(countP(conf.width))} 个参数，${swapped?"交换地址规则的新问法":splitName[state.live.split]}共 ${num(cases[state.live.split])} 题。单次结果使用种子 ${conf.seed}，每 ${Math.floor(conf.steps/25)} 步记录一次。`;
  }
  chooseButtons("live-split",state.live.split);
  if(failText){
    take("live","当前浏览器无法运行本地训练，请在 Chrome 或 Edge 中打开完整网页。已保存的多种子结果仍可查阅。","查看实验","#encoding");
  }else if(swapped){
    const [normal,shift]=[1,3].map(i=>step.scores[1][i]);
    take("live",`保持模型和答案不变。对齐组原先答对 <strong>${normal.ok}/256</strong>，交换后答对 <strong>${shift.ok}/256（${pct(ratio(shift),2)}）</strong>。训练题里推断出的规则不再适用于这两种问法。`,"查看单题","","sample");
  }else if(liveKey){
    take("live",`训练题选出的系数为 <strong>${liveKey.learned}</strong>，经验条件熵为 ${round(liveKey.entropy,3)} bit，次优为 ${round(liveKey.nextH,3)} bit。${done?"可在下方检查单道题。":"搜索不使用留出问法和新实体。"}`,done?"查看单题":"","",done?"sample":"");
  }else{
    take("live",`生成系数用来创建题目。程序只读取训练输入和标签，<strong>从 128 个候选中找出规则</strong>，无须输入正确系数给估计器。`);
  }
  if(done){
    showQuestion();
    csvData.live=[["seed","generator","fitted","width","params","step","mode","split","correct","n","accuracy"],
      ...historyLive.flatMap(point=>modes.slice(0,2).flatMap((m,j)=>[...splits,"swapped"].map((s,i)=>{
        const v=point.scores[j][i];
        return [conf.seed,conf.key,liveKey.learned,conf.width,countP(conf.width),point.t,m,s,v.ok,v.n,ratio(v)];
      })))];
  }
}
function abortLive(){
  ++flag;
  if(running)running.terminate();
  running=null;
}
function resetLive(){
  abortLive();historyLive=[];liveKey=null;failText="";
  $("swap").checked=false;
  $("form").value="3";$("pool").value="old";$("entity").value="23";
  renderLive();
}
function startLive(){
  if(running){abortLive();renderLive();return;}
  resetLive();
  const config=getConfig(),token=flag;
  let url;
  const onFail=reason=>{
    if(token!==flag)return;
    abortLive();failText=String(reason);console.error(reason);renderLive();
  };
  try{
    url=URL.createObjectURL(new Blob([jsWorker],{type:"text/javascript"}));
    running=new Worker(url);
    running.onerror=e=>onFail(e.message);
    running.onmessage=e=>{
      if(token!==flag)return;
      const msg=e.data;
      if(msg.kind==="error"){onFail(msg.error);return;}
      if(msg.kind==="key"){liveKey=msg;return;}
      historyLive.push(msg);
      if(msg.t===config.steps)abortLive();
      renderLive();
    };
    running.postMessage(config);
    renderLive();
  }catch(e){onFail(e);}
  finally{if(url)setTimeout(()=>URL.revokeObjectURL(url),1000);}
}
function showQuestion() {
  const point=historyLive.at(-1);
  if(!point?.scores[0][0].preds)return;
  const g=Math.min(127,Math.max(0,Math.floor(+$("entity").value||0)));
  $("entity").value=g;
  const j=+$("form").value,isNew=$("pool").value==="new";
  const i=isNew?2:heldForms.includes(j)?1:0;
  const swapped=i===1&&swapping();
  const e=evenAddress(g)^Number(isNew),conf=getConfig(),u=e^addressShift(swapped?9-j:j,conf.key);
  const forms=[knownForms,heldForms,[0,1,2,3,4,5,6,7,8,9]][i];
  const q=g*forms.length+forms.indexOf(j);
  const pred=point.scores.map(a=>a[swapped?3:i].preds[q]);
  const gold=conf.labels[e];
  const group=items=>"<div>"+items.map(t=>'<span class="fact-cell">'+t+'</span>').join("")+"</div>";
  $("example").innerHTML=group([swapped?"新问法 · 已交换地址规则":splitName[splits[i]],`原始地址 <code>${bits(u)}</code>`,
    `对齐地址 <code>${bits(u^addressShift(j,liveKey.learned))}</code>`,
    `问法 <code>${j.toString(2).padStart(4,"0")}</code>`])
    +group([`正确答案 <b>${gold}</b>`,`原始编号预测 <b class="raw">${pred[0]}</b>（${pred[0]===gold?"正确":"错误"}）`,
       `规则对齐预测 <b class="aligned">${pred[1]}</b>（${pred[1]===gold?"正确":"错误"}）`]);
}
function findExample(){
  const point=historyLive.at(-1);
  if(!point?.scores[0][1].preds)return;
  const h=+$("entity").value,index=swapping()?3:1;
  for(let i=1;i<=256;++i){
    const p=(h*2+Number($("form").value==="6")+i)%256;
    if(point.scores[0][index].preds[p]!==point.scores[1][index].preds[p]){
      $("entity").value=Math.floor(p/2);
      $("form").value=heldForms[p%2];$("pool").value="old";showQuestion();return;
    }
  }
  $("example").textContent="这次训练中，两组在全部留出问法上的预测都相同。";
}
