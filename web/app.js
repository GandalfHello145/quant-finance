'use strict';
const byId = id => document.getElementById(id);
const canvas = byId('chart'), ctx = canvas.getContext('2d');
const repo = 'https://github.com/GandalfHello145/quant-finance/blob/main/';
const blue='#2456d9', teal='#008679', slate='#53637d', navy='#122743', light='#d6e0ee';
const methods=['Plain MC','Antithetic','Control','Sobol'];
const parameters=['κ','θ','ξ','ρ','v₀'], base=[2,.04,.5,-.7,.04];
const f=(x,n=2)=>Number(x).toFixed(n);
const pct=x=>f(100*x)+'%';
const key=(c,t)=>'<span><i class="key" style="background:'+c+'"></i>'+t+'</span>';
const trials={
  surface:{
    title:'Volatility <br><em>surface</em>',
    intro:'How does an option’s price translate into volatility? Choose a strike and maturity, then inspect the same contract on the curve.',
    views:['3D surface','Smile'], question:'Why does the surface slope down?',
    examples:[['3-month skew',80,3],['At the money',100,12],['Far wing',130,24]],
    file:'web/surface.csv', theory:'docs/theory.md#5-a-single-half-strip-fourier-pricing-integral',
    math:'Each of the 1,342 grid points is a Fourier call price under the Heston model. The implied volatility is the nonnegative Black–Scholes volatility that reproduces this price.'
      +'<math display="block"><msub><mi>C</mi><mi>BS</mi></msub><mo>(</mo><mi>K</mi><mo>,</mo><mi>T</mi><mo>;</mo><msub><mi>σ</mi><mi>imp</mi></msub><mo>)</mo><mo>=</mo><msub><mi>C</mi><mi>Heston</mi></msub><mo>(</mo><mi>K</mi><mo>,</mo><mi>T</mi><mo>)</mo></math>'
      +'The grid covers integer strikes 70–130 and maturities 3–24 months. The surface joins neighboring points for display. Each slider setting reads an actual computed contract. Prices use 512 quadrature nodes and are in the same units as the stock.'
  },
  hedging:{
    title:'Hedging <br><em>costs</em>',
    intro:'Does more frequent trading still help after fees? Compare adjusting the hedge every step with adjusting it every fourth step.',
    views:['Baseline','Replication'],question:'When does the ranking change?',
    examples:[['Free trading',0],['Between roots',12],['High fees',20]],
    file:'paper/frontier.csv',theory:'docs/hedging.md#2-self-financing-accounting',
    math:'Let X denote terminal profit before fees and D the terminal value of one basis point of trading fees, including financing. With positions independent of the fee b, the empirical mean squared error is quadratic.'
      +'<math display="block"><mi>M</mi><mo>(</mo><mi>b</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac><munder><mo>∑</mo><mi>i</mi></munder><msup><mrow><mo>(</mo><msub><mi>X</mi><mi>i</mi></msub><mo>−</mo><mi>b</mi><msub><mi>D</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup></math>'
      +'The chart takes its square root. Both policies use the initial implied volatility and the same 8,192 simulated paths within each run. There are 256 time steps in the year. Entry, rebalancing and liquidation all incur costs. A basis point is 0.01%.'
  },
  sampling:{
    title:'Monte Carlo <br><em>error</em>',
    intro:'Compare four estimators with a Fourier price of 8.33579. Switch to time steps to isolate the effect of refining the simulation grid.',
    views:['Estimators','Time steps'],question:'What does the interval cover?',
    examples:[['Plain Monte Carlo',0],['Scrambled Sobol',3],['Coarsest grid',0,1]],
    file:'research/baseline/estimators.csv',theory:'docs/theory.md#8-sampling-uncertainty-and-discretization-error',
    math:'For independent identically distributed payoffs on grid h, with finite variance, the mean squared error relative to the continuous price is the sum of sampling variance and squared bias.'
      +'<math display="block"><mi>MSE</mi><mo>=</mo><mfrac><mrow><mi>Var</mi><mo>(</mo><msub><mi>P</mi><mi>h</mi></msub><mo>)</mo></mrow><mi>N</mi></mfrac><mo>+</mo><msup><mrow><mo>(</mo><mi>𝔼</mi><mo>[</mo><msub><mi>P</mi><mi>h</mi></msub><mo>]</mo><mo>−</mo><mi>C</mi><mo>)</mo></mrow><mn>2</mn></msup></math>'
      +'Independent units are paths, antithetic pairs, control-adjusted paths conditional on an independent pilot, or randomized scramble means. The estimator comparison uses 256 steps. Computational budgets differ. Time refinement uses antithetic pairs.'
  },
  calibration:{
    title:'Calibration <br><em>sensitivity</em>',
    intro:'Small changes to option quotes can move fitted parameters. Compare three noisy fits against the parameters that generated the original prices.',
    views:['Fit 1','Fit 2','Fit 3'],question:'Which parameter moves most?',
    examples:[['Mean reversion',0],['Vol of vol',2],['Correlation',3]],
    file:'research/baseline/quote_sensitivity.csv',theory:'docs/theory.md#10-calibration-is-an-inverse-problem',
    math:'Each fit uses 20 synthetic quotes with independent Gaussian price perturbations of standard deviation 0.02, clipped to call bounds. Eight clean holdout quotes test the fitted model at other maturities.'
      +'<math display="block"><mi>F</mi><mo>(</mo><mi>p</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><munder><mo>∑</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><msup><mrow><mo>(</mo><msub><mi>C</mi><mi>i</mi></msub><mo>(</mo><mi>p</mi><mo>)</mo><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup></math>'
      +'Weights are one here. The vertical scale divides each signed change by the absolute value of its original parameter. The sign of the correlation change therefore remains meaningful. Three fits illustrate sensitivity but cannot give a reliable parameter distribution.'
  }
};
let page, mode, a, b, turn, tilt, w, h, drag, pointMap, fromX;
function control(id,label,lo,hi,value,step,first,last){
  return '<div><div class="row"><label for="'+id+'">'+label+'</label><output id="'+id+'val" for="'+id+'"></output></div>'
    +'<input type="range" min="'+lo+'" max="'+hi+'" step="'+step+'" value="'+value+'" id="'+id+'">'
    +'<div class="row bounds"><span>'+first+'</span><span>'+last+'</span></div></div>';
}
function setControls(){
  const controls=byId('controls');
  if(page==='surface') controls.innerHTML=control('a','Strike price',70,130,a,1,70,130)+control('b','Maturity',3,24,b,1,'3 mo','24 mo');
  if(page==='hedging') controls.innerHTML=control('a','One-way fee',0,20,a,.1,'0 bp','20 bp');
  if(page==='sampling') controls.innerHTML=mode ? control('a','Grid steps',0,6,a,1,8,512) : control('a','Estimator',0,3,a,1,'Plain MC','Sobol');
  if(page==='calibration') controls.innerHTML=control('a','Parameter',0,4,a,1,'κ','v₀');
  for(const el of controls.querySelectorAll('input')){
    el.oninput=()=>{if(el.id==='a')a=+el.value;else b=+el.value;update()};
  }
}
function selectView(i){
  mode=i;
  if(page==='sampling')a=i?5:0;
  setControls();update();
}
function reset(){
  page=Object.hasOwn(trials,location.hash.slice(1)) ? location.hash.slice(1) : 'surface';
  const trial=trials[page];
  for(const link of document.querySelectorAll('nav a')){
    if(link.hash==='#'+page)link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
  mode=0;turn=.32;tilt=.25;drag=null;
  a=page==='surface'?100:page==='hedging'?12:0;b=12;
  byId('title').innerHTML=trial.title;
  byId('description').textContent=trial.intro;
  byId('question').textContent=trial.question;
  byId('method').innerHTML=trial.math+'<p>Baseline · Spot 100, annual rate 2%, no dividends, κ = 2, θ = 0.04, ξ = 0.5, ρ = −0.7, v₀ = 0.04. All results use synthetic pricing-measure data.</p>';
  byId('math').open=false;
  byId('theory').href=repo+trial.theory;
  byId('views').replaceChildren(...trial.views.map((label,i)=>{
    const button=document.createElement('button');button.textContent=label;
    button.onclick=()=>selectView(i);return button;
  }));
  byId('examples').replaceChildren(...trial.examples.map(([label,x,y])=>{
    const button=document.createElement('button');button.textContent=label;
    button.onclick=()=>{a=x;if(page==='surface')b=y;if(page==='sampling')mode=y||0;setControls();update()};return button;
  }));
  setControls();update();
}
const at=(k,m)=>data.grid[(m-3)*61+k-70];
function rmse(i,t){const [,c,l,q]=data.fees[mode*4+i];return Math.sqrt(c+t*(l+t*q))}
function change(i){return (data.cal[mode][i]-base[i])/Math.abs(base[i])}
function update(){
  const trial=trials[page];
  let stats, note, caption, value;
  const mesh=page==='surface'&&!mode;
  canvas.tabIndex=mesh?0:-1;
  canvas.title=mesh?'Drag or use the arrow keys to rotate. Tap a grid point to select it.':'Use the controls or tap the chart.';
  canvas.style.cursor=mesh?'grab':'crosshair';
  canvas.style.touchAction=mesh?'none':'pan-y';
  [...byId('views').children].forEach((el,i)=>el.setAttribute('aria-pressed',mode===i));
  byId('data').href=repo+(page==='sampling'&&mode?'research/baseline/time_convergence.csv':trial.file);
  if(page==='surface'){
    const [,,price,iv]=at(a,b);
    value=a;byId('bval').textContent=b+' mo';byId('b').setAttribute('aria-valuetext',b+' months');
    stats=['Implied volatility',pct(iv),'Call price',f(price,4)];
    note='At '+b+' months, implied volatility falls from '+pct(at(70,b)[3])+' at strike 70 to '+pct(at(130,b)[3])+' at 130. In this model, a negative correlation between stock and variance shocks makes downside protection relatively expensive.';
    caption=mesh?'<span>Drag to rotate · Tap a point</span><span>14%<i class="ramp"></i>30% IV</span>':key(blue,b+'-month implied volatility')+key(teal,'Selected strike');
  }else if(page==='hedging'){
    value=f(a,1)+' bp';
    const one=rmse(0,a),four=rmse(1,a);
    stats=['Every step',f(one,4),'Every fourth',f(four,4)];
    note='At '+value+', trading '+(one<four?'every step':'every fourth step')+' has the lower root mean squared error in this sample. The fitted crossing is '+(mode?'12.76':'10.92')+' bp. At 12 bp the two samples disagree, a reminder that the crossing varies with the simulated paths.';
    caption=key(blue,'Every step')+key(teal,'Every fourth step');
  }else if(page==='sampling'){
    const [est,lo,hi,se,n]=mode?data.steps[a].slice(1):data.sampling[a];
    value=mode?data.steps[a][0]:methods[a];
    stats=['Estimate',f(est,5),'Standard error',f(se,5)];
    note='The 95% interval ['+f(lo,4)+', '+f(hi,4)+'] uses '+(mode?'32,768':n.toLocaleString('en-US'))+' independent units. It '+(lo<=data.ref&&hi>=data.ref?'contains':'misses')+' the Fourier reference. The interval quantifies sampling error for a discrete grid. Bias from time stepping can remain.';
    caption=key(blue,'Estimate and 95% interval')+key(teal,'Fourier price');
  }else{
    value=['κ · Speed','θ · Long variance','ξ · Vol of vol','ρ · Correlation','v₀ · Initial variance'][a];
    stats=['Original '+parameters[a],f(base[a],5),'Fitted '+parameters[a],f(data.cal[mode][a],5)];
    const j=parameters.reduce((best,_,i)=>Math.abs(change(i))>Math.abs(change(best))?i:best,0);
    note='In fit '+(mode+1)+', '+parameters[j]+' moves most in relative terms ('+pct(Math.abs(change(j)))+'). The model’s pricing RMSE is '+f(data.cal[mode][5],5)+' on the noisy training set and '+f(data.cal[mode][6],5)+' on the clean holdout. A close price fit can still leave parameters uncertain.';
    caption=key(blue,'Selected parameter')+key('#a4badf','Other parameters');
  }
  byId('aval').textContent=value;byId('a').setAttribute('aria-valuetext',value);
  byId('a').value=a;if(byId('b'))byId('b').value=b;
  byId('note').textContent=note;byId('caption').innerHTML=caption;
  byId('stats').innerHTML=[0,2].map(i=>'<div><small>'+stats[i]+'</small><strong>'+stats[i+1]+'</strong></div>').join('');
  canvas.setAttribute('aria-label',trial.views[mode]+'. '+stats.join(' ')+'. '+note);
  draw();
}
function line(points,color=light,width=1,dash=[]){
  ctx.beginPath();for(const [x,y] of points)ctx.lineTo(x,y);
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
}
function label(t,x,y,align='center',color=slate,weight=450){
  ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillStyle=color;
  ctx.font=weight+' '+(w<470?12:14)+'px system-ui';ctx.fillText(t,x,y);
}
function marker([x,y],c,size=5){
  ctx.beginPath();ctx.arc(x,y,size,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();
  ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke();
}
function tag(t,[x,y]){
  ctx.font='600 14px system-ui';
  const width=ctx.measureText(t).width+22;
  const left=Math.max(2,Math.min(w-width-2,x-width/2));
  y=Math.max(2,y-46);
  ctx.beginPath();ctx.roundRect(left,y,width,31,7);ctx.fillStyle=navy;ctx.fill();
  label(t,left+width/2,y+15,'center','white',600);
}
const ramp=[[39,33,149],[40,87,234],[23,141,218],[19,188,187],[120,217,147],[243,223,99]];
function color(iv){
  const u=Math.max(0,Math.min(4.9999,(iv-.14)/.16*5));
  const i=Math.floor(u);
  return 'rgb('+ramp[i].map((x,j)=>Math.round(x+(u-i)*(ramp[i+1][j]-x))).join(',')+')';
}
function surface(){
  const left=w<470?35:52, right=w-25, top=44, bottom=h-56, span=bottom-top;
  function project(k,m,iv){
    const x=(k-70)/60,y=(m-3)/21,z=(iv-.13)/.17;
    return [left+(right-left)*((1-turn)*x+turn*y),
            bottom-span*(tilt*(1-x)+(.16+turn*.42)*y+z*(.86-tilt))];
  }
  const floor=(k,m)=>project(k,m,.13);
  for(let k=70;k<=130;k+=10){
    const p=floor(k,3);
    line([p,floor(k,24)]);label(k,p[0],p[1]+16);
  }
  for(const m of [3,6,12,18,24]){
    const p=floor(130,m);
    line([floor(70,m),p]);if(m>3&&!(w<480&&m===6))label(m,p[0]+7,p[1]+6,'left');
  }
  const axis=floor(100,3), far=floor(130,14);
  label('Strike',axis[0],axis[1]+42,'center',navy,600);
  label(w<460?'Months':'Maturity (mo)',Math.min(w-50,far[0]+22),far[1]+46,'center',navy,600);
  const x0=floor(70,3)[0];
  line([floor(70,3),project(70,3,.30)]);
  for(let t=14;t<=30;t+=4){
    const y=project(70,3,t/100)[1];line([[x0-4,y],[x0,y]],slate);
    label(t+'%',x0-7,y,'right');
  }
  label('IV',x0-8,project(70,3,.30)[1]-20,'right',navy,650);
  pointMap=data.grid.map(([k,m,,iv])=>project(k,m,iv));
  const point=(k,m)=>pointMap[(m-3)*61+k-70];
  // Paint from the distant edge toward the viewer. Use the actual price lattice.
  for(let m=24;m>3;m--){
    for(let k=70;k<130;k++){
      const corners=[point(k,m),point(k+1,m),point(k+1,m-1),point(k,m-1)];
      const fill=color((at(k,m)[3]+at(k+1,m-1)[3])/2);
      ctx.beginPath();for(const p of corners)ctx.lineTo(...p);ctx.closePath();
      ctx.fillStyle=ctx.strokeStyle=fill;ctx.lineWidth=1.1;ctx.fill();ctx.stroke();
    }
  }
  for(let k=70;k<=130;k+=2)line(Array.from({length:22},(_,i)=>point(k,i+3)),'#122c6355',.85);
  for(let m=3;m<=24;m++)line(Array.from({length:61},(_,i)=>point(i+70,m)),'#11245066',.85);
  const selected=point(a,b);
  line([point(a,3),...Array.from({length:22},(_,i)=>point(a,i+3))],'#ffffffdf',1.8);
  line(Array.from({length:61},(_,i)=>point(i+70,b)),'#ffffffed',2);
  line([selected,floor(a,b)],navy,1.3,[4,4]);
  marker(selected,navy,6);tag(pct(at(a,b)[3]),selected);
}
function axes(min,max,yTicks,labels,title,xTitle,percentage=false){
  const L=54,R=w-21,T=49,B=h-56,slot=(R-L)/labels.length;
  const X=i=>L+slot*(i+.5),Y=v=>B-(B-T)*(v-min)/(max-min);
  label(title,L,T-28,'left',navy,600);
  for(const t of yTicks){
    const y=Y(t);line([[L,y],[R,y]],t===0?'#889ab7':light);
    label(t+(percentage?'%':''),L-9,y,'right');
  }
  labels.forEach((v,i)=>label(v,X(i),B+19,'center',slate,500));
  label(xTitle,(L+R)/2,B+46,'center',navy,550);
  fromX=x=>Math.max(0,Math.min(labels.length-1,Math.floor((x-L)/slot)));
  return {X,Y,L,R,T,B,slot};
}
function lines(){
  const smile=page==='surface',lo=smile?70:0,hi=smile?130:20;
  const {L,R,T,B,Y}=smile?axes(12,31,[12,16,20,24,28],[],'Implied volatility','Strike',true):
    axes(2.3,2.95,[2.3,2.4,2.5,2.6,2.7,2.8,2.9],[],'Terminal RMSE','One-way fee (bp)');
  const X=v=>L+(R-L)*(v-lo)/(hi-lo);
  for(let i=lo;i<=hi;i+=smile?10:5)label(i,X(i),B+19);
  fromX=x=>Math.round((lo+(hi-lo)*Math.min(1,Math.max(0,(x-L)/(R-L))))*(smile?1:10))/(smile?1:10);
  line([[X(a),T],[X(a),B]],slate,1.2,[4,4]);
  if(smile){
    const curve=Array.from({length:61},(_,i)=>[X(70+i),Y(100*at(70+i,b)[3])]);
    const grad=ctx.createLinearGradient(0,T,0,B);grad.addColorStop(0,'#426bee45');grad.addColorStop(1,'#426bee04');
    ctx.beginPath();ctx.moveTo(L,B);for(const p of curve)ctx.lineTo(...p);
    ctx.lineTo(R,B);ctx.closePath();ctx.fillStyle=grad;ctx.fill();
    line(curve,blue,3);marker(curve[a-70],teal,7);tag(pct(at(a,b)[3]),curve[a-70]);
  }else{
    for(const i of [1,0]){
      const c=i?teal:blue;
      line(Array.from({length:201},(_,j)=>[X(j/10),Y(rmse(i,j/10))]),c,3);
      marker([X(a),Y(rmse(i,a))],c,6);
    }
    const root=mode?12.75797184:10.92163986;
    tag(f(root)+' bp',[X(root),Y(rmse(0,root))]);
  }
}
function sampling(){
  const names=mode?data.steps.map(row=>row[0]):w<520?['Plain','Pair','CV','Sobol']:methods;
  const {X,Y,L,R}=axes(8.18,8.56,[8.2,8.3,8.4,8.5],names,'Estimated call price',mode?'Time steps':'Estimator');
  line([[L,Y(data.ref)],[R,Y(data.ref)]],teal,2,[5,4]);
  (mode?data.steps:data.sampling).forEach((row,i)=>{
    const [est,low,high]=mode?row.slice(1):row,x=X(i),c=a===i?blue:'#7b94bc';
    line([[x,Y(low)],[x,Y(high)]],c,a===i?4:2);
    for(const v of [low,high])line([[x-8,Y(v)],[x+8,Y(v)]],c,2);
    marker([x,Y(est)],c,i===a?7:5);
  });
}
function calibration(){
  const {X,Y,slot}=axes(-10,5,[-10,-8,-6,-4,-2,0,2,4],parameters,'Change from baseline','Heston parameter',true);
  for(let i=0;i<5;i++){
    const d=change(i),y=Y(100*d);
    ctx.fillStyle=i===a?blue:'#a4badf';
    ctx.fillRect(X(i)-slot*.29,Y(0),slot*.58,y-Y(0));
    label(pct(d),X(i),y+(d<0?16:-16),'center',i===a?blue:slate,550);
  }
}
function draw(){
  const ratio=Math.min(3,window.devicePixelRatio||1);
  w=canvas.clientWidth;h=canvas.clientHeight;if(!w||!h)return;
  canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio);
  ctx.lineJoin='round';ctx.lineCap='round';pointMap=fromX=null;
  if(page==='surface'&&!mode)surface();
  else if(page==='sampling')sampling();
  else if(page==='calibration')calibration();
  else lines();
}
canvas.onkeydown=e=>{
  if(!pointMap||!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key))return;
  e.preventDefault();
  turn=Math.max(.2,Math.min(.5,turn+.03*((e.key==='ArrowRight')-(e.key==='ArrowLeft'))));
  tilt=Math.max(.14,Math.min(.42,tilt+.03*((e.key==='ArrowDown')-(e.key==='ArrowUp'))));
  draw();
};
canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,turn,tilt};
  if(fromX){a=fromX(e.offsetX);update()}
};
canvas.onpointermove=e=>{
  if(!drag)return;
  if(pointMap){
    turn=Math.max(.2,Math.min(.5,drag.turn+(e.clientX-drag.x)/w*.52));
    tilt=Math.max(.14,Math.min(.42,drag.tilt+(e.clientY-drag.y)/h*.55));
    draw();
  }else if(fromX){a=fromX(e.offsetX);update()}
};
canvas.onpointerup=e=>{
  if(drag&&pointMap&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5){
    let best=Infinity;
    pointMap.forEach(([x,y],i)=>{
      const d=Math.hypot(x-e.offsetX,y-e.offsetY);
      if(d<best){best=d;[a,b]=data.grid[i]}
    });
    update();
  }
  drag=null;
};
canvas.onlostpointercapture=()=>drag=null;
byId('reset').onclick=reset;
byId('save').onclick=()=>{
  const output=document.createElement('canvas'),p=canvas.width/w;
  output.width=canvas.width;output.height=canvas.height+Math.round(115*p);
  const c=output.getContext('2d');c.scale(p,p);c.fillStyle='white';c.fillRect(0,0,w,h+115);
  c.fillStyle=navy;c.font='bold 16px system-ui';
  c.fillText(byId('title').textContent+' · '+trials[page].views[mode],10,25,w-20);
  c.font='13px system-ui';c.fillText([...document.querySelectorAll('output')].map(e=>e.textContent).join(' · ')+' · Heston synthetic data',10,47,w-20);
  c.drawImage(canvas,0,53,w,h);
  const legend=pointMap?'Implied volatility · 14% (indigo) to 30% (yellow)':
    [...byId('caption').children].map((el,i)=>(i?(page==='calibration'?'Light blue · ':'Teal · '):'Blue · ')+el.textContent).join('   /   ');
  c.fillText(legend,10,h+78,w-20);
  c.fillText('Volatility Lab · GandalfHello145/quant-finance',10,h+101,w-20);
  const link=document.createElement('a');link.download='heston-'+page+'.png';link.href=output.toDataURL();link.click();
};
window.addEventListener('hashchange',reset);
reset();new ResizeObserver(draw).observe(canvas);
