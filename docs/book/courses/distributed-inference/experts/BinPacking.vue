<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["还剩两位","贪心放满","保留互补组合"]
const rows=computed(()=>[[[9,6],[8,7]],[[9,6,5],[8,7,1]],[[9,8,1],[7,6,5]]][pick.value])
const sum=row=>row.reduce((s,x)=>s+x,0)
</script>

<template>
  <figure class="di cp ep" data-demo="BinPacking">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div v-for="(row,r) in rows" :key="r" class="state">
      <div class="tally"><b>卡 {{r}}</b> 已放 {{sum(row)}} 项</div>
      <div class="cells"><span v-for="j in 3" :key="j" :class="{on:row[j-1]}">{{row[j-1]||'空'}}</span></div>
      <div class="bar"><i :style="{width:sum(row)/20*100+'%'}"></i></div>
    </div>
    <div class="readout" aria-live="polite">{{pick?'最大 '+Math.max(...rows.map(sum))+'，平均下界 18。':'只剩 5 和 1，每卡还需 3 才能均衡。'}}</div>
    <figcaption>每格是一位不可拆分的专家，数字是调用次数。条长按 20 项对齐。</figcaption>
  </figure>
</template>
