<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import records from '../../../../../examples/inference-optimization/results/graphs/schedule.json'
const r=ref(1),which=ref('B')
const plans=records.data.plans
const ptr=computed(()=>plans[which.value].merge)
const slots=computed(()=>Array.from({length:14},(_,i)=>plans.B.merge.findIndex(j=>j>i)-1))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">B 写了十项，合并时按哪张表读</div>
    <div class="controls"><button type="button" v-for="k in ['B','A']" :key="k" :aria-pressed="k===which" @click="which=k">{{k==='B'?'B 的表':'错用 A 的表'}}</button></div>
    <div class="readout">行边界 [{{ptr.join(', ')}}]</div>
    <div class="controls"><button v-for="n in 4" :key="n" type="button" :aria-pressed="r===n-1" @click="r=n-1">行 {{n-1}}</button></div>
    <div class="cells">
      <div v-for="(owner,i) in slots" :key="i" :class="{on:i>=ptr[r]&&i<ptr[r+1],bad:(i>=ptr[r]&&i<ptr[r+1]&&owner!==r)}">
        <small>{{i}}</small><b>{{owner<0?'空':'行'+owner}}</b>
      </div>
    </div>
    <div class="result" aria-live="polite">取 [{{ptr[r]}}, {{ptr[r+1]}})。
      {{slots.slice(ptr[r],ptr[r+1]).some(o=>o<0)?'读到了 B 没有写过的位置。':slots.slice(ptr[r],ptr[r+1]).some(o=>o!==r)?'读入了其他行的结果。':'本行的结果恰好齐全。'}}
    </div>
  </div>
  <figcaption>每格上方是局部结果的下标，下方是它的来源。边框标记拟读取的范围，警示色指出与目标行不符的项。空格仅表示 B 没有写入。</figcaption>
</figure>
</template>

<style scoped>
.cells{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:4px}
.cells div{border-radius:5px;background:var(--box);text-align:center;padding:4px 0;font-size:12px}
.cells b{display:block}
.cells .on{color:var(--tone);box-shadow:inset 0 0 0 2px currentColor;background:var(--sel)}
.cells .bad{color:var(--alert);background:var(--box)}
</style>
