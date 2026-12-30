<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const turn=ref(1)
const trace=[
 [['A',0,64,85,'0.2492']],
 [['A',64,21,85,'0.9946'],['B',0,43,89,'0.3229']],
 [['B',43,46,89,'0.00000915']]
]
const rows=computed(()=>{
  let pos=0
  return trace[turn.value].map(([req,p,n,L,y])=>{
    pos+=n
    return {req,p,n,L,y,done:p+n===L,last:pos-1}
  })
})
const output=computed(()=>rows.value.map(r=>r.done?r.y:'None').join(', '))
</script>

<template>
<figure class="ve vc gen ext" data-demo="PoolCursor">
<div class="controls"><button v-for="i in 3" :key="i" @click="turn=i-1" :aria-pressed="turn===i-1">第 {{i}} 轮</button></div>
<b>本批行号</b>
<div class="strip"><i v-for="r in rows" :key="r.req" :style="{flex:r.n}" :class="{alt:r.req==='B'}">{{r.req}} {{r.last+1-r.n}}–{{r.last}}</i></div>
<div v-for="r in rows" :key="r.req" class="detail">
<b>{{r.req}} · 取第 {{r.last}} 行 → {{r.y}}</b>
<div>{{r.p}} + {{r.n}} = {{r.p+r.n}} / {{r.L}}　<span :class="r.done?'pass':'stop'">{{r.done?'已完成':'输入未完'}}</span></div>
</div>
<figcaption aria-live="polite">本轮给主机的结果 [{{output}}]。条带只画实际输入，行号从 0 开始。</figcaption>
</figure>
</template>
