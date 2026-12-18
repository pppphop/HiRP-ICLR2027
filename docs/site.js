const $ = id => document.getElementById(id);
const ns = 'http://www.w3.org/2000/svg';
function svg(parent, tag, attrs, label) {
  const node = document.createElementNS(ns, tag);
  for (const [k,v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (label != null) node.textContent = label;
  parent.append(node);
  return node;
}

// Two graph neighborhoods frame the title. Coordinates stay fixed across visits.
document.querySelectorAll('.network').forEach((art, side) => {
  let seed = side ? 159 : 88;
  const rand = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const color = side ? '#037e73' : '#2b60aa';
  const nodes = [];
  for (const [cx,cy,rx,ry,count] of [[22,116,115,92,16],[93,305,145,134,21],[30,508,132,74,15],[238,431,77,64,9]]) {
    for(let i=0;i<count;i++) {
      const a=rand()*Math.PI*2, r=Math.sqrt(rand());
      const x=cx+rx*Math.cos(a)*r, y=cy+ry*Math.sin(a)*r;
      if(nodes.every(p=>Math.hypot(p.x-x,p.y-y)>19)) nodes.push({x,y});
    }
  }
  const used = new Set();
  nodes.forEach((p,i)=>{
    const nearest = nodes.map((q,j)=>({j,d:Math.hypot(p.x-q.x,p.y-q.y)})).sort((a,b)=>a.d-b.d);
    nearest.slice(1,6).forEach(({j,d})=>{
      if(d>141 || used.has(j+':'+i))return;
      const q = nodes[j];
      svg(art,'line',{x1:p.x,y1:p.y,x2:q.x,y2:q.y,stroke:color,'stroke-opacity':0.16+rand()*0.22,'stroke-width':1.15});
      used.add(i+':'+j);
    });
  });
  nodes.forEach(({x,y},i)=>{
    const size=2.4+rand()*4.7;
    if(i%6===1)svg(art,'circle',{cx:x,cy:y,r:size*2.3,fill:color,opacity:0.10});
    svg(art,'circle',{cx:x,cy:y,r:size,fill:i%5===0?'white':color,stroke:color,'stroke-width':1.6,opacity:0.52+rand()*0.44});
  });
});

function distribute(){
  const amount=Number($('share').value);
  for(const [name,amountHere,id] of [['C',amount,'left'],['D',35-amount,'right']]){
    const bar=$('class'+name);
    bar.style.width=amountHere+'%';
    bar.textContent=amountHere>=14?amountHere+'%':'';
    $(id).textContent=name+' '+amountHere+'%';
  }
  $('share').setAttribute('aria-valuetext','C '+amount+' percent, D '+(35-amount)+' percent');
}
$('share').oninput=distribute;
distribute();

// Seed 88, ten-task stream. Instagram has paired measurements at the endpoints.
const data = {
  History: [[49.69,49.39,50.44,50.69,50.81,51.13,50.80,51.51,52.30,54.72,52.64],
            [49.69,25.91,25.54,4.43,12.10,8.55,13.20,11.82,9.99,0.55,1.46]],
  Computer: [[64.30,63.83,63.98,64.97,65.17,65.21,65.38,65.36,66.20,61.72,60.62],
             [64.30,45.78,9.17,31.35,7.49,12.98,25.03,36.95,11.75,10.12,16.93]],
  Instagram: [[62.04,61.55],[62.04,64.46]]
};
let domain='History';
const chart=$('curve');
const palette=['#067467','#2855a2'];
function draw(){
  const series=data[domain], end=series[0].length-1;
  const bars=end===1;
  const width=chart.clientWidth, height=chart.clientHeight;
  const left=32, right=width-15, top=15, base=height-32;
  const x=i=>left+(right-left)*(bars?(i+.5)/2:i/end);
  const y=v=>base-(base-top)*v/70;
  chart.replaceChildren();
  chart.setAttribute('viewBox','0 0 '+width+' '+height);
  chart.setAttribute('aria-label',domain+' zero-shot accuracy. HiRP '+series[0].join(', ')+'. GraphCLIP '+series[1].join(', ')+'.');
  const label=(a,b,str,anchor='middle')=>svg(chart,'text',{x:a,y:b,'font-size':13,fill:'#536980','text-anchor':anchor},str);
  for(let tick=0;tick<=70;tick+=10){
    svg(chart,'line',{x1:left,x2:right,y1:y(tick),y2:y(tick),stroke:'#dce5ec'});
    label(left-9,y(tick)+4,tick,'end');
  }
  series[0].forEach((_,i)=>label(x(i),base+22,bars?['Pretrained','Task 10'][i]:i));
  const guide=svg(chart,'line',{stroke:'#8799af','stroke-dasharray':'4 4',y1:top,y2:base});
  const focus=[];
  series.forEach((values,k)=>{
    const color=palette[k];
    if(bars){
      const w=Math.min(48,(right-left)/8);
      values.forEach((v,i)=>svg(chart,'rect',{x:x(i)+(k?2:-w-2),y:y(v),width:w,height:base-y(v),rx:3,fill:color}));
    }else{
      svg(chart,'polyline',{points:values.map((v,i)=>x(i)+','+y(v)).join(' '),fill:'none',stroke:color,'stroke-linejoin':'round','stroke-width':3});
      values.forEach((v,i)=>svg(chart,'circle',{cx:x(i),cy:y(v),r:width<450?3.2:4.2,stroke:'white','stroke-width':1.4,fill:color}));
      focus.push(svg(chart,'circle',{r:6,stroke:color,fill:'white','stroke-width':3}));
    }
  });
  let active=end;
  function highlight(i) {
    active=i;
    guide.setAttribute('x1',x(i));guide.setAttribute('x2',x(i));
    focus.forEach((dot,k)=>{
      dot.setAttribute('cx',x(i));dot.setAttribute('cy',y(series[k][i]));
    });
    $('atStage').textContent=domain+' · '+(i===0?'Pretrained':'Task '+(bars?10:i));
    $('hirp').textContent=series[0][i].toFixed(2)+'%';
    $('ft').textContent=series[1][i].toFixed(2)+'%';
  }
  function track(e){
    const fraction=(e.clientX-chart.getBoundingClientRect().left-left)/(right-left);
    highlight(Math.max(0,Math.min(end,Math.round(fraction*end))));
  }
  chart.onpointermove=chart.onpointerdown=track;
  chart.onpointerleave=e=>{if(e.pointerType==='mouse')highlight(end)};
  chart.setAttribute('tabindex','0');
  chart.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){
      e.preventDefault();
      highlight(e.key==='Home'?0:e.key==='End'?end:Math.max(0,Math.min(end,active+(e.key==='ArrowLeft'?-1:1))));
    }
  };
  $('xlabel').textContent=bars?'':'Completed tasks';
  $('chartNote').textContent='Single run (seed 88). '+(bars?'Paired results are available before training and after task 10.':'Task 0 is the pretrained model.')+' Tap the chart or use the left and right arrow keys to compare values.';
  highlight(end);
}
const buttons=document.querySelectorAll('.buttons button');
buttons.forEach(button=>button.onclick=()=>{
  domain=button.textContent;
  buttons.forEach(b=>b.setAttribute('aria-pressed',b===button));
  draw();
});
new ResizeObserver(draw).observe(chart);
draw();

$('copy').onclick=async function(){
  const bib=$('bib'), label=this.querySelector('span');
  try{
    await navigator.clipboard.writeText(bib.textContent);
    label.textContent='Copied';
  }catch{
    const range=document.createRange();
    range.selectNodeContents(bib);
    const selection=getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    label.textContent=document.execCommand('copy')?'Copied':'Text selected';
  }
  setTimeout(()=>label.textContent='Copy BibTeX',1900);
};

