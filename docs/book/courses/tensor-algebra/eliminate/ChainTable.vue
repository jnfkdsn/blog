<script setup>
import { computed, ref } from 'vue'
import '../unit.css'

const dims=[8,16,2,12,5]
const letters=' ABCD'
const indices=[1,2,3,4]
const table={}
const order=[]
for(let length=1;length<=4;length++){
  for(let l=1;l+length-1<=4;l++){
    const r=l+length-1
    const choices=[]
    for(let s=l;s<r;s++){
      const a=table[[l,s]].cost, b=table[[s+1,r]].cost, last=dims[l-1]*dims[s]*dims[r]
      choices.push({s,a,b,last,cost:a+b+last})
    }
    const best=choices.reduce((x,y)=>x.cost<=y.cost?x:y,{cost:Infinity})
    table[[l,r]]={l,r,choices,cost:length===1?0:best.cost,split:best.s}
    order.push(table[[l,r]])
  }
}
const pos=ref(order.length-1)
const cell=computed(()=>order[pos.value])
const cut=ref(cell.value.split)
function select(i){
  pos.value=i
  cut.value=cell.value.split
}
const tree=computed(()=>{
  const nodes=[],links=[],visited=[]
  function visit(l,r,depth){
    const x=43*(l+r-1),y=19+depth*46
    const c=table[[l,r]],s=depth?c.split:cut.value
    const node={x,y,l,r,text:l===r?letters[l]:'['+l+', '+r+']'}
    nodes.push(node)
    visited.push(c)
    if(l===r)return {...node,name:letters[l]}
    const left=visit(l,s,depth+1),right=visit(s+1,r,depth+1)
    links.push({parent:node,child:left},{parent:node,child:right})
    return {...node,name:'('+left.name+' × '+right.name+')'}
  }
  const root=visit(cell.value.l,cell.value.r,0)
  return {nodes,links,visited,name:root.name,height:Math.max(...nodes.map(n=>n.y))+19}
})
</script>

<template>
 <figure class="ta-figure">
  <figcaption>矩阵链的区间代价与切口</figcaption>
  <div class="ta-bar">
   <button @click="select(0)">从对角线开始</button>
   <button :disabled="pos===order.length-1" @click="select(pos+1)">下一格</button>
   <button @click="select(order.length-1)">完整方案</button>
  </div>
  <div class="ta-grid" style="grid-template-columns:1.4em repeat(4,minmax(0,1fr))">
   <small>l＼r</small><b v-for="i in indices" :key="i">{{i}}</b>
   <template v-for="l in indices" :key="l">
    <b>{{l}}</b>
    <template v-for="r in indices" :key="r">
     <span v-if="l>r"></span>
     <button v-else :aria-label="'查看区间 '+l+' 到 '+r"
       :aria-pressed="cell===table[[l,r]]" :class="{'ta-alt':tree.visited.slice(1).includes(table[[l,r]])}"
       @click="select(order.indexOf(table[[l,r]]))">
       {{order.indexOf(table[[l,r]])<=pos?table[[l,r]].cost:'·'}}
     </button>
    </template>
   </template>
  </div>
  <small>格内是最少乘法次数。选任一上三角格，查看填到这里时的表。</small>
  <div class="ta-note" aria-live="polite">
   <b>区间 [{{cell.l}}, {{cell.r}}]　最少 {{cell.cost}} 次</b>
   <div v-if="!cell.split">单张 {{letters[cell.l]}}，形状 {{dims[cell.l-1]}} × {{dims[cell.r]}}，无须相乘。</div>
   <template v-else>
    <div>试选最后一刀。子区间仍用各自的最优方案。</div>
    <button class="choice" v-for="c in cell.choices" :key="c.s" @click="cut=c.s" :aria-pressed="cut===c.s">
     s = {{c.s}}　{{c.a}} + {{c.b}} + {{c.last}} = {{c.cost}}
    </button>
    <div>表中记录 s = {{cell.split}}。{{cell.split===cut?'当前为最优切分。':'当前仅试算，未改写最优值。'}}</div>
   </template>
   <svg :viewBox="'0 0 344 '+tree.height" role="img" :aria-label="'计算树 '+tree.name">
    <line v-for="({parent:p,child:c},i) in tree.links" :key="i" :x1="p.x" :y1="p.y" :x2="c.x" :y2="c.y" stroke="currentColor"/>
    <g v-for="(v,i) in tree.nodes" :key="v.text" :transform="'translate('+v.x+','+v.y+')'">
     <rect x="-30" y="-15" width="60" height="30" rx="7" :fill="i?'var(--ta-alt)':'var(--ta-active)'" stroke="currentColor"/>
     <text text-anchor="middle" y="5" :fill="i?'var(--ta-warm)':'var(--ta-ink)'">{{v.text}}</text>
    </g>
   </svg>
   <div class="expr">{{tree.name}}</div>
  </div>
 </figure>
</template>
<style scoped>
.ta-grid{align-items:center}
.ta-grid button{min-height:34px}
.ta-grid button[aria-pressed=true]{border:2px solid var(--ta-accent)}
button:disabled{opacity:.52;cursor:default}
.ta-figure .choice{display:block;width:100%;margin:5px 0;padding:5px 2px}
svg{display:block;width:100%;max-width:410px;margin:12px auto 4px;font-size:17px}
.expr{text-align:center;font-weight:600}
</style>
