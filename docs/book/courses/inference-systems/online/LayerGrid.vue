<script setup>
import {computed,ref} from 'vue'
import '../performance/panels.css'
const mode=ref('chunks'), i=ref(1), timed=ref(false)
const plans={
  chunks:{label:'按位置切',cuts:[0,6,6,6],groups:[39,39,38],times:[5,6,7]},
  even:{label:'每组两层',cuts:[0,2,4,6],groups:[16,32,16],times:[4,8,3]},
  split:{label:'按开销分组',cuts:[0,3,4,6],groups:[22,26,16],times:[6,6,3]}
}
const plan=computed(()=>plans[mode.value])
function state(layer,col){
  const n=mode.value==='chunks'?col:plan.value.cuts.findIndex(end=>end>=layer)
  return n<i.value?'done':n===i.value?'now':'later'
}
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(p,k) in plans" :key="k" :aria-pressed="mode===k" @click="mode=k">{{p.label}}</button>
      </div>
      <div class="opts"><button v-for="j in 3" :key="j" :aria-pressed="i===j" @click="i=j">第 {{j}} 轮</button></div>
      <div class="grid"><span></span><span v-for="j in 3" :key="j">{{16*(j-1)}}–{{16*j-1}}</span><span>旧请求</span></div>
      <div v-for="l in 6" :key="l" class="grid">
        <span>层 {{l}}</span><span v-for="c in 3" :key="c" :class="state(l,c)">{{ {done:'已有',now:'本轮',later:'待算'}[state(l,c)]}}</span>
        <span class="dec">解码</span>
      </div>
      <div class="line"><b>轮末另留的边界激活</b><output aria-live="polite">{{mode!=='chunks'&&i!==3?'第 '+plan.cuts[i]+' 层后 48 行':'无'}}</output></div>
      <div class="opts">
        <button :aria-pressed="!timed" @click="timed=false">小模型专家组</button>
        <button :aria-pressed="timed" @click="timed=true">假设轮时</button>
      </div>
      <div v-if="!timed" class="line" aria-live="polite">本轮 {{plan.groups[i-1]}} 组<span>最多 {{Math.max(...plan.groups)}} 组 · 合计 {{plan.groups.reduce((a,b)=>a+b,0)}} 组</span></div>
      <div v-else class="line" aria-live="polite">本轮用时 {{plan.times[i-1]}} ms<span>最长 {{Math.max(...plan.times)}} ms · 合计 {{plan.times.reduce((a,b)=>a+b,0)}} ms</span></div>
    </div>
    <figcaption>左三列表示新提示的位置，单元格表示该层相应区间的 KV 进度。旧请求每轮经过六层。专家组数来自六层教学模型的执行，毫秒数是另一份独立的假设。</figcaption>
  </figure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:.9fr repeat(4,1fr);gap:4px;text-align:center;font-size:13px;margin:4px 0}
.grid span{padding:4px 0;border-radius:4px}
.grid .now{background:var(--vp-c-brand-1);color:var(--vp-c-bg)}
.grid .done,.grid .dec{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1)}
.grid .later{border:1px dashed var(--vp-c-divider)}
@media(max-width:430px){.grid{font-size:11px}}
</style>
