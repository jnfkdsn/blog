<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const r=ref(3),bad=ref(false)
const t=computed(()=>Math.floor(r.value/2))
const inv=[8,0,4,9,1,12,10,13,11,2], ids=[3,0,2,3,0,4,3,4,3,0]
</script>
<template>
<figure class="ker chain">
<div class="panel">
 <div class="top">同一张 Top-2 分派表，两次不同的读取</div>
 <label class="line">分派编号<input v-model.number="r" type="range" min="0" max="9"><b>{{ r }}</b></label>
 <div class="path">
  <span>调度</span><b>表位置 {{ inv[r] }} → 专家 {{ ids[r] }}，分派 {{ r }}</b>
  <span>第一次</span><b>输入 X[{{ t }}] → 投影 Z[{{ r }}]</b>
  <span>激活</span><b>中间行 A[{{ r }}]</b>
  <span>第二次</span><b :class="{warn:bad&&r!==t}">读取 A[{{ bad?t:r }}] → 结果 D[{{ r }}]</b>
 </div>
 <div class="options"><button :aria-pressed="!bad" @click="bad=false">下投影除以 1</button><button @click="bad=true" :aria-pressed="bad">误用除数 2</button></div>
 <div class="answer" aria-live="polite">{{ !bad?'正确恢复同一分派的激活。':r===0?'分派 0 恰好读对了，换一个编号再看。':'错读了分派 '+t+' 的激活。' }} 最终由 D[{{ 2*t }}] 与 D[{{ 2*t+1 }}] 共同写出第 {{ t }} 行。</div>
</div>
<figcaption>使用第 31 章按编号正序散布的十次分派。可以只改下投影的除数，检查最早出错的位置。</figcaption>
</figure>
</template>
<style scoped>
.path{display:grid;grid-template-columns:54px 1fr;align-items:center;gap:5px;margin:14px 0}
.path b{background:var(--tile);padding:6px 9px;border-radius:5px;color:var(--ac)}
.path .warn{background:var(--warm);color:var(--amber)}
</style>
