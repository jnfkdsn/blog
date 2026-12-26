<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const partial=ref(false), right=ref(true), overflow=ref(false)
const x=computed(()=>overflow.value ? 2147483647 : 8)
const hasResult=computed(()=>!right.value || !partial.value)
const name=computed(()=>right.value?'t2.1':'t0.1')
const log=computed(()=>{
  if(hasResult.value && overflow.value) return '第一次加法溢出，没有调用，也没有进入 B3。'
  if(overflow.value) return '记录 2147483647，进入 B3 后加法溢出。'
  if(!hasResult.value) return '记录 8，进入 B3 再计算 8 + 1，返回 9。'
  return '记录 9。'+(partial.value?'B3 仍执行加法，返回 9。':'B3 的 φ 选取 '+name.value+'，返回 9。')
})
</script>

<template>
  <StudyFigure label="在合流处寻找 x + 1 的已有结果">
    <div class="controls">
      <button :aria-pressed="!partial" @click="partial=false">两路都算</button>
      <button :aria-pressed="partial" @click="partial=true">仅左路算</button>
    </div>
    <div class="arms">
      <button v-for="r in [false,true]" :key="String(r)" :aria-pressed="right===r" @click="right=r">
        {{ r?'B2 右路':'B1 左路' }}<br>
        <b>{{r && partial?'只调用外部':(r?'t2.1':'t0.1')+' = x + 1'}}</b><br>
        调用参数 {{ r && partial?'x':'x + 1' }}
      </button>
    </div>
    <div class="join">↘　 B3　 ↙</div>
    <div class="sheet">{{partial?'右路缺少结果，保留加法。':'两边各有代表，可以用 φ。'}}</div>
    <div class="controls">
      <button :aria-pressed="!overflow" @click="overflow=false">x = 8</button>
      <button :aria-pressed="overflow" @click="overflow=true">x 取最大值</button>
    </div>
    <div aria-live="polite">
      <div class="value">{{right?'B2':'B1'}}，x = {{x}}</div>
      {{log}}
    </div>
    <div class="hint">按钮选择要运行的分支。能否构造 φ 取决于整张图，与这次选了哪条路无关。</div>
  </StudyFigure>
</template>

<style scoped>
.arms{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.arms button{padding:9px 3px}
.join{text-align:center;color:var(--muted);margin:5px 0}
</style>
