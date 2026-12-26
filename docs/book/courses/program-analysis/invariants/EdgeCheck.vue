<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const cases = [
 {name:'真实上界',h:12,b:9,r:12,step:1},
 {name:'缩小 B',h:12,b:8,r:12,step:1},
 {name:'放宽 H、R',h:13,b:9,r:13,step:1},
 {name:'限定为四的倍数',h:12,b:8,r:12,step:4}
]
const mode=ref(0)
const rows=computed(()=>{
 const {h,b,r,step}=cases[mode.value]
 const vals=(limit:number)=>Array.from({length:Math.floor(limit/step)+1},(_,i)=>i*step)
 const H=vals(h),B=vals(b),R=vals(r).filter(x=>x>=10)
 function edge(name:string,from:number[],to:number[],add=0){
   const x=from.find(v=>!to.includes(v+add))
   return {name, ok:x===undefined, msg:x===undefined?'通过':x+' → '+(x+add)}
 }
 return [edge('E → H',[0],H), edge('H → B',H.filter(x=>x<10),B),edge('B → H',B,H,4),
         edge('H → R',H.filter(x=>x>=10),R),edge('R 读表',R,Array.from({length:13},(_,i)=>i))]
})
</script>
<template>
<StudyFigure label="检查候选表 · 哪一条边没有封闭">
  <div class="controls"><button v-for="(v,j) in cases" :key="j" :aria-pressed="j===mode" @click="mode=j">{{v.name}}</button></div>
  <div class="ranges">
    <span v-if="mode===3">H ∈ {0, 4, 8, 12}　B ∈ {0, 4, 8}　R = 12</span>
    <span v-else>H ∈ [0, {{cases[mode].h}}]　B ∈ [0, {{cases[mode].b}}]　R ∈ [10, {{cases[mode].r}}]</span>
  </div>
  <div class="sheet" aria-live="polite">
    <div v-for="row in rows" :key="row.name" class="item"><span>{{row.name}}</span>
      <strong :class="row.ok?'value':'bad'">{{row.ok?'通过':'未通过　'+row.msg}}</strong>
    </div>
  </div>
  <div class="hint">失败行列出一项允许的输入和它产生的结果。所有候选都用同一段程序检查。</div>
</StudyFigure>
</template>
<style scoped>
.ranges{margin:12px 0;line-height:1.9}
.item{display:flex;justify-content:space-between;padding:5px 3px;gap:5px}
.item + .item{border-top:1px solid var(--line)}
.bad{color:var(--accent)}
</style>
