<script setup>
import { ref } from 'vue'
import Diagram from '../planning/Diagram.vue'
const m=ref(7)
</script>
<template>
  <Diagram title="固定块宽为四行，观察每种批量需要几次调用">
    <div class="switches">
      <button v-for="n in [2,3,4,5,6,7,8]" :key="n" :aria-pressed="m===n" @click="m=n">{{n}} 行</button>
    </div>
    <div class="strip">
      <span v-for="j in 8" :key="j" :class="{faint:j>m}">{{j<=m?j-1:'·'}}</span>
      <b v-for="q in Math.floor(m/4)" :key="'b'+q" class="mark">rows4({{4*(q-1)}})</b>
      <i v-for="r in m%4" :key="'t'+r">单</i>
    </div>
    <div class="note" aria-live="polite">q = {{Math.floor(m/4)}}，r = {{m%4}}。{{m<4?'没有完整块。':m===8?'第二块从第 4 行开始。':'整个区间 4 至 7 都只用一次四行调用。'}}{{m%4?'单行调用处理余下 '+(m%4)+' 行。':'无尾部。'}}</div>
  </Diagram>
</template>
<style scoped>
.strip { display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); gap:4px; text-align:center; margin:12px 0 18px; }
.strip b {grid-column:span 4;}
.strip b,.strip i { border:1px solid var(--art-line); border-radius:6px; padding:5px 0; font-size:.82rem; font-style:normal; }
</style>
