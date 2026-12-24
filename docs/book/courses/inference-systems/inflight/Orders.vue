<script setup>
import {ref,computed} from 'vue'
import '../recovery/trace.css'
const paths = []
for(let i=0;i<4;i++) for(let j=i+1;j<5;j++){
  const other=['R','N','D']
  paths.push(Array.from({length:5},(_,n)=>n===i?'O':n===j?'H':other.shift()).join(''))
}
const active=ref('RNDOH'), safe=ref(false)
const names={O:'旧写', H:'旧回调', R:'授权', N:'新写', D:'读取'}
const rows=computed(()=>{
  let value='空', read='—'
  return [...active.value].map(op=>{
    if(op==='O'||op==='N') value=op==='O'?'旧':'新'
    if(op==='D') read=value
    return {op,value,read}
  })
})
function toggle(){
  safe.value=!safe.value
  if(safe.value&&!active.value.startsWith('O')) active.value='ORNDH'
}
</script>
<template>
<figure class="restore-fig">
  <strong>新读者看见的值与最后留下的值</strong>
  <div class="opts"><button :aria-pressed="safe" @click="toggle">强制旧写早于授权</button>可选 {{safe?4:10}} 种</div>
  <div class="opts">
    <button v-for="s in paths" :key="s" :aria-pressed="s===active" :disabled="safe&&!s.startsWith('O')" @click="active=s">{{s}}</button>
  </div>
  <div class="matrix">
    <b>事件</b><span v-for="r in rows" :key="r.op" class="blue">{{r.op}}<br>{{names[r.op]}}</span>
    <b>槽内</b><span v-for="r in rows" :key="'v'+r.op" :class="r.value==='旧'?'gold':'teal'">{{r.value}}</span>
    <b>读到</b><span v-for="r in rows" :key="'r'+r.op" :class="r.read==='旧'?'gold':'teal'">{{r.read}}</span>
  </div>
  <div class="note" aria-live="polite">读取时是{{rows.at(-1).read}}值，最终留下{{rows.at(-1).value}}值。{{active.startsWith('R')?'授权时旧写尚未完成。':'授权时旧写已经完成。'}}</div>
  <figcaption>自左向右为事件顺序。回调 H 已按身份丢弃，不改变物理槽。</figcaption>
</figure>
</template>
<style scoped>
button:disabled{opacity:.38;cursor:default}
.matrix{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.2rem;text-align:center;align-items:stretch;font-size:.83rem}
.matrix>*{border-radius:4px;padding:.3rem 0;align-content:center}
@media(max-width:420px){.matrix{font-size:.72rem}}
</style>
