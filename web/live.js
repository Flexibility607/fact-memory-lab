/* In-browser training. Pure JS, no remote model, no downloaded tensors. */
"use strict";

const formsIn = [0,1,2,4,5,7,8,9], formsOut = [3,6];
function evenWord(g) {
  let p = g;
  p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
  return (g << 1) | (p & 1);
}
function shiftFor(j, a) { return evenWord((j*a) % 128); }
function rawTable(labels, key, which) {
  const forms = which === "seen" ? formsIn : which === "unseen" ? [0,1,2,3,4,5,6,7,8,9] : formsOut;
  const inputs = new Uint16Array(128*forms.length), y = new Uint8Array(inputs.length);
  let i=0;
  for(let g=0; g<128; ++g) {
    const e = evenWord(g) ^ Number(which === "unseen");
    for(const j of forms) {
      // In the negative control, change only the address mapping on forms
      // 3 and 6. The visible form, the correct label and the fitted key stay fixed.
      const convention=which==="swapped" ? (j===3?6:3) : j;
      inputs[i]=((e ^ shiftFor(convention, key))<<4) | j;
      y[i++]=labels[e];
    }
  }
  return {inputs, y};
}
function estimate({inputs, y}) {
  const n=inputs.length;
  const loss=[];
  const counts = new Uint16Array(2560), totals = new Uint16Array(256);
  const term = new Float64Array(n+1);
  for(let i=1;i<=n;++i) term[i]=i*Math.log2(i);
  for(let a=0; a<128; ++a) {
    counts.fill(0); totals.fill(0);
    for (let i=0;i<n;++i) {
      const addr=(inputs[i]>>4) ^ shiftFor(inputs[i]&15, a);
      ++counts[addr*10+y[i]];
      ++totals[addr];
    }
    let s=0;
    for(const m of totals) s+=term[m];
    for(const m of counts) s-=term[m];
    loss.push({a, h:Math.max(0,s/n)});
  }
  loss.sort((x,y)=>x.h-y.h || x.a-y.a);
  return loss;
}
function features({inputs, y}, a) {
  const x=new Float64Array(inputs.length*12);
  for (let i=0;i<inputs.length;++i) {
    let word=inputs[i] ^ (shiftFor(inputs[i]&15, a)<<4);
    for(let k=0;k<12;++k) x[i*12+k]=((word>>(11-k))&1)*2-1;
  }
  return {x,y};
}
function rng32(seed) {
  return function() {
    seed=(seed+0x6d2b79f5)|0;
    let z=Math.imul(seed ^ (seed>>>15),seed|1);
    z ^= z + Math.imul(z^(z>>>7),z|61);
    return ((z^(z>>>14))>>>0)/4294967296;
  };
}
function initModel(width, seed) {
  const v=new Float64Array(23*width+10), r=rng32(seed);
  for(let i=0;i<v.length;++i) v[i]=(2*r()-1)/Math.sqrt(i<13*width ? 12 : width);
  const temp=()=>new Float64Array(v.length);
  return {w:width,v,grad:temp(),mom:temp(),var2:temp(),h:new Float64Array(width),
          z:new Float64Array(10),t:0};
}
/* Row-major input weights, then biases, then [hidden, class] and class biases. */
function forward(net, x, off) {
  const {w,v,h,z}=net;
  const base=13*w;
  for(let c=0;c<10;++c) z[c]=v[23*w+c];
  for(let k=0;k<w;++k) {
    let u=v[12*w+k];
    const offset=k*12;
    for(let d=0;d<12;++d) u+=x[off+d]*v[offset+d];
    h[k]=Math.max(0,u);
    if(u>0) for(let c=0;c<10;++c) z[c]+=u*v[base+k*10+c];
  }
  return z;
}
function step(net, batch) {
  const {v,mom,var2,w,h,grad}=net, {x,y}=batch;
  grad.fill(0);
  let ce=0;
  for(let i=0;i<y.length;++i) {
    const off=i*12, z=forward(net,x,off);
    let hi=z[0];
    for(let c=1;c<10;++c) if(z[c]>hi) hi=z[c];
    const gold=z[y[i]];
    let sum=0;
    for(let c=0;c<10;++c) { z[c]=Math.exp(z[c]-hi); sum+=z[c]; }
    ce+=Math.log(sum)+hi-gold;
    for(let c=0;c<10;++c) {
      z[c]=z[c]/sum-(c===y[i]?1:0);
      grad[23*w+c]+=z[c];
    }
    for(let k=0;k<w;++k) {
      if(h[k]===0) continue;
      let back=0;
      const q=13*w+k*10;
      for(let c=0;c<10;++c) {
        grad[q+c]+=h[k]*z[c];
        back+=v[q+c]*z[c];
      }
      grad[12*w+k]+=back;
      for(let d=0;d<12;++d) grad[k*12+d]+=x[off+d]*back;
    }
  }
  ++net.t;
  const c1=1-.9**net.t, c2=1-.999**net.t;
  for(let k=0;k<v.length;++k) {
    const g=grad[k]/y.length;
    mom[k]=.9*mom[k]+.1*g;
    var2[k]=.999*var2[k]+.001*g*g;
    v[k]-=.03*(mom[k]/c1)/(Math.sqrt(var2[k]/c2)+1e-8);
  }
  return ce/(y.length*Math.LN2);
}
function evaluate(net,batch,save=false) {
  const {x,y}=batch;
  let ok=0;
  const preds=save?new Uint8Array(y.length):null;
  for(let i=0;i<y.length;++i) {
    const z=forward(net,x,i*12);
    let top=0;
    for(let c=1;c<10;++c) if(z[c]>z[top]) top=c;
    if(top===y[i]) ++ok;
    if(save) preds[i]=top;
  }
  return {ok,n:y.length,preds};
}
function simulate({seed,labels,key,width,steps},send) {
  const raw=["seen","held","unseen","swapped"].map(set=>rawTable(labels,key,set));
  const ranking=estimate(raw[0]), learned=ranking[0].a;
  send({kind:"key", learned, entropy:ranking[0].h, nextH:ranking[1].h});
  const sets=[0,learned].map(a=>raw.map(t=>features(t,a)));
  const nets=[initModel(width,seed),initModel(width,seed)];
  const stride=Math.max(1,Math.floor(steps/25));
  for(let t=0;t<=steps;++t) {
    if(t>0) for(let m=0;m<2;++m) step(nets[m],sets[m][0]);
    if(t%stride===0 || t===steps) {
      const scores=nets.map((net,m)=>sets[m].map(b=>evaluate(net,b,t===steps)));
      send({kind:"tick",t,scores});
    }
  }
}
if(typeof module!=="undefined" && module.exports) {
  module.exports={evenWord,shiftFor,rawTable,features,estimate,initModel,forward,step,evaluate,simulate};
} else if (typeof self!=="undefined" && typeof self.document==="undefined") {
  self.onmessage=ev=>{
    try { simulate(ev.data, data=>self.postMessage(data)); }
    catch(error) { self.postMessage({kind:"error",error:String(error)}); }
  };
}
