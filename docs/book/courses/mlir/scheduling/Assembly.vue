<script setup>
import { computed, ref } from 'vue'
const t=ref(2)
const tiles=[[0,0,2,3],[0,3,2,2],[2,0,1,3],[2,3,1,2]]
const tile=computed(()=>tiles[t.value-1])
const owner=p=>2*Math.floor(p/10)+Math.floor((p%5)/3)+1
</script>

<template>
  <section class="bench" aria-label="从未指定的整张量到四次写回">
    <strong>从未指定的整张量到四次写回</strong>
    <div class="bar"><label>完成 {{t}} 块 <input v-model.number="t" type="range" min="0" max="4"></label></div>
    <div class="gridbox" style="--cols:5">
      <span v-for="p in 15" :key="p" :class="owner(p-1)===t?'pick':owner(p-1)>t?'muted':''">{{owner(p-1)>t?'?':owner(p-1)}}</span>
    </div><small>格中数字是写它的块序号，? 表示尚未承诺内容。</small>
    <div class="result" aria-live="polite"><template v-if="tile">本块从 ({{tile[0]}},{{tile[1]}}) 开始，写入 {{tile[2]}}×{{tile[3]}} 项。</template><template v-else>初始目的张量来自 tensor.empty。</template> 已确定 {{[0,6,10,13,15][t]}} / 15 项。</div>
  </section>
</template>

<style scoped>
@import './board.css';

</style>
