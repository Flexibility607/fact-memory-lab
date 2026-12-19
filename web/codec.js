/* A real source codec. Public, message-independent random reconstruction
   vectors, one search per block. All byte streams are big endian. */
const blockCode=(()=>{
  const n=25, count=65536, seedBook=90017;
  let reconstructions=null;
  function digits(length,seed){
    let z=seed|0;
    const out=new Uint8Array(length);
    for(let i=0;i<length;){
      z=(z+0x6d2b79f5)|0;
      let t=Math.imul(z^(z>>>15),z|1);
      t^=t+Math.imul(t^(t>>>7),t|61);
      t=(t^(t>>>14))>>>0;
      if(t<4294967290)out[i++]=t%10;
    }
    return out;
  }
  function getBook(){
    if(!reconstructions)reconstructions=digits(n*count,seedBook);
    return reconstructions;
  }
  function encode(y){
    if(y.length!==250)throw new Error("Expected 250 symbols");
    const book=getBook(),payload=new Uint8Array(20);
    for(let group=0;group<10;group++){
      let best=26,index=0;
      for(let j=0;j<count;j++){
        let d=0;
        for(let k=0;k<n;k++){
          d+=Number(y[group*n+k]!==book[j*n+k]);
          if(d>=best)break;
        }
        if(d<best){best=d;index=j;}
      }
      payload[2*group]=index>>>8;
      payload[2*group+1]=index&255;
    }
    return payload;
  }
  function decode(payload){
    const book=getBook(),y=new Uint8Array(250);
    if(payload.length!==20)throw new Error("Expected 20 bytes");
    for(let group=0;group<10;group++){
      const at=n*(256*payload[2*group]+payload[2*group+1]);
      y.set(book.subarray(at,at+n),group*n);
    }
    return y;
  }
  function encode48(y){
    let value=BigInt(y.subarray(0,48).join(""));
    const payload=new Uint8Array(20);
    for(let j=19;j>=0;j--){payload[j]=Number(value&255n);value>>=8n;}
    return payload;
  }
  function decode48(payload){
    if(payload.length!==20)throw new Error("Expected 20 bytes");
    let value=0n;
    for(const byte of payload)value=(value<<8n)|BigInt(byte);
    const y=new Uint8Array(250);
    y.set([...value.toString().padStart(48,"0")].map(Number));
    return y;
  }
  // If W is the distance to one random codeword, W ~ Binomial(25, .9).
  // E[min W_i] is the sum of the minimum's positive tail probabilities.
  function prediction(){
    let p=10**(-n),cdf=0,mean=0;
    for(let i=0;i<n;i++){
      cdf+=p;
      mean+=Math.exp(count*Math.log1p(-cdf));
      p*=9*(n-i)/(i+1);
    }
    return mean/n;
  }
  function trial(seed){
    const y=digits(250,seed),packet=encode(y),short=encode48(y);
    const decoded=decode(packet),prefix=decode48(short);
    const misses=z=>y.reduce((a,v,i)=>a+Number(v!==z[i]),0);
    return {y,packet,short,decoded,prefix,err:misses(decoded),prefixErr:misses(prefix)};
  }
  return {trial,encode,decode,encode48,decode48,digits,prediction,seedBook};
})();
if(typeof module!=="undefined"&&module.exports)module.exports=blockCode;

function codecControls(){
  let roundNo=0;
  const hex=bytes=>Array.from(bytes,b=>b.toString(16).padStart(2,"0")).join("");
  function run(){
    const seed=3407+roundNo++, a=blockCode.trial(seed);
    const d=inverse10(160/250),e=blockCode.prediction(),f=.9*(250-48)/250;
    const shown=(wrong)=>`${wrong} / 250（${pct(wrong/250,1)}）`;
    const tr=(name,seen,actual)=>[name,actual,pct(seen,2),pct(.5*seen+.45,2)];
    $("code-stats").innerHTML=table(["方案","本次已见答错","已见期望错率","总期望错率"],[
      tr("只保留前 48 个",f,shown(a.prefixErr)),tr("分组向量量化",e,shown(a.err)),
      tr("理论下界",d,"无对应码字")]);
    const chunks=hex(a.packet).match(/.{4}/g);
    $("code-payload").textContent=chunks.join(" ");
    const idx=a.packet[0]*256+a.packet[1];
    const row=z=>Array.from(z.subarray(0,25),(v,i)=>i&&i%5===0?" "+v:v).join("");
    $("code-example").innerHTML=`<p>答案种子 ${seed}，第 1 组使用码本第 ${num(idx)} 号向量（从 0 编号）。</p><div class="code-row">原答案 <code>${row(a.y)}</code></div><div class="code-row">解码后 <code>${row(a.decoded)}</code></div>`;
    csvData.packet=[["seed","book_seed","block_1based","index_0based","first48_hex","vq_hex","symbol_1based","answer","first48_prediction","vq_prediction"],
        ...Array.from(a.y,(v,i)=>[seed,blockCode.seedBook,Math.floor(i/25)+1,parseInt(chunks[Math.floor(i/25)],16),
          "0x"+hex(a.short),"0x"+hex(a.packet),i+1,v,a.prefix[i],a.decoded[i]])];
  }
  $("codec").addEventListener("toggle",()=>{
    if($("codec").open&&!roundNo)run();
  });
  $("new-message").addEventListener("click",run);
}
