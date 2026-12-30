<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
import record from '../../../../../examples/distributed-inference/collectives/results/streams.json'

const n = ref(3)
const sample = computed(() => {
  const { serial, parallel } = record.pairs[n.value - 1]
  return [serial, parallel]
})
const windowMs = Math.ceil(Math.max(...record.pairs.map(
  ({serial, parallel}) => Math.max(serial[4], parallel[4])
)))
function parts([a,b,c,d,e]) {
  const i = Math.max(0, Math.min(b,d) - Math.max(a,c))
  return [b-a, d-c, e - (b-a) - (d-c) + i, i]
}
const change = computed(() => {
  const [s,p] = sample.value.map(parts)
  return p.map((v,i) => v-s[i])
})
const diff = computed(() => sample.value[0][4] - sample.value[1][4])
const signed = x => (x>0 ? '+' : '') + x.toFixed(3)
</script>
<template>
  <figure class="di" data-demo="PairedStreams">
<div class="choose">
      <button v-for="v in [1,3,24,27]" :key="v" :aria-pressed="n===v" @click="n=v">第 {{v}} 对</button>
    </div>
    <label>查看第 {{n}} / {{record.pairs.length}} 对
      <input type="range" v-model.number="n" min="1" :max="record.pairs.length" step="1" aria-label="计时样本编号">
    </label>
    <div class="keys"><span>矩阵乘</span><span>回传到主机</span></div>
    <div class="state">
      <div v-for="(r,j) in sample" :key="j" class="trace">{{j?'并发':'串行'}} · 共同耗时 {{r[4].toFixed(3)}} ms
        <div v-for="u in [0,2]" :key="u" class="rail">
          <i :class="{alt:u===2}" :style="{left:r[u]*100/windowMs+'%',width:(r[u+1]-r[u])*100/windowMs+'%'}"></i>
          <em :style="{left:r[4]*100/windowMs+'%'}"></em>
        </div>
      </div>
    </div>
    <div class="readout" aria-live="polite">
      第 {{n}} 对，并发时交集 {{change[3].toFixed(3)}} ms。与串行相比{{diff>0?'节省':'增加'}} {{Math.abs(diff).toFixed(3)}} ms。
      <div>矩阵乘 {{signed(change[0])}}，复制 {{signed(change[1])}}，其余空隙 {{signed(change[2])}} ms。</div>
    </div>
    <figcaption>共同起点对齐，横轴 0–{{windowMs}} ms。竖线表示等到两项完成的时刻。各项变化按并发减串行计算，正值表示这部分耗时增加。</figcaption>
  </figure>
</template>
<style scoped>
@container (max-width:315px){.choose{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}}
.rail em{position:absolute;top:0;bottom:0;border-right:2px solid var(--vp-c-text-1)}.trace+.trace{margin-top:17px}
</style>
