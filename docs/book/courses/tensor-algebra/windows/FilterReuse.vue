<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const active=ref([4])
const a=[2,-1,3], b=[-2,4,5]
const cells=Array.from({length:9},(_,i)=>i)
const get=(xs,i,j)=>i<0||j<0||i>=3||j>=3?0:xs[3*i+j]
const row=k=>Math.floor(k/3), col=k=>k%3
const h=cells.map(k=>b.reduce((s,v,i)=>s+v*get(cells.map(j=>j+1),row(k),col(k)+i-1),0))
const y=cells.map(k=>a.reduce((s,v,i)=>s+v*get(h,row(k)+i-1,col(k)),0))
const uses=computed(()=>cells.map(k=>active.value.filter(t=>col(k)===col(t)&&Math.abs(row(k)-row(t))<=1).length))
const cost=computed(()=>3*(uses.value.filter(Boolean).length+active.value.length))
function toggle(k){active.value=active.value.includes(k)?active.value.filter(t=>t!==k):[...active.value,k]}
</script>
<template>
  <figure class="ta-figure">
    <figcaption>点选要交付的输出，观察横向结果被用几次</figcaption>
    <div class="ta-bar">
      <button @click="active=[4]">只求中心</button>
      <button @click="active=[1,4]">再算上方</button>
      <button @click="active=cells">整幅图</button>
    </div>
    <div class="matrices">
      <div>
        <small>输出 Y</small>
        <div class="ta-grid" style="--n:3">
          <button v-for="k in cells" :key="k" @click="toggle(k)" :aria-pressed="active.includes(k)"
            :aria-label="'选择输出 '+row(k)+' 行 '+col(k)+' 列，值 '+y[k]">{{ y[k] }}</button>
        </div>
      </div>
      <div>
        <small>中间结果 H 与使用次数</small>
        <div class="ta-grid" style="--n:3">
          <span v-for="k in cells" :key="k" class="ta-cell" :class="uses[k]>1?'ta-alt':uses[k]?'ta-hit':''">
            {{ uses[k]?h[k]:'—' }}<small>{{ uses[k] }} 次</small>
          </span>
        </div>
      </div>
    </div>
    <div class="ta-note" aria-live="polite">直接法 {{ 9*active.length }} 次乘法。两遍法先用 {{ cost-3*active.length }} 次，再用 {{ 3*active.length }} 次，共 {{ cost }} 次。</div>
  </figure>
</template>
<style scoped>
.matrices {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(185px,100%),1fr));gap:10px}
.matrices .ta-grid {margin-top:6px;grid-auto-rows:50px}
</style>
