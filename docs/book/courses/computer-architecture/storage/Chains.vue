<script setup>
import {ref,computed} from 'vue'
import data from './samples.js'
import '../circuits/circuit.css'
const at=ref(1), chains=ref(false)
const options=computed(()=>chains.value?data.chains:data.stream.slice(0,4))
const rec=computed(()=>options.value[at.value])
const cap=computed(()=>chains.value?rec.value.chains:rec.value.entries)
</script>
<template>
<figure class="ckt chains">
  <div class="top">100 个不同块 · 每块 64 B</div>
  <div class="bar">
    <button :aria-pressed="!chains" @click="chains=false;at=1">地址全就绪</button>
    <button :aria-pressed="chains" @click="chains=true;at=2">20 项，改变依赖</button>
  </div>
  <div v-for="(r,i) in options" :key="i">
    <button class="band" :aria-pressed="i===at" @click="at=i">
      <span>{{chains?r.chains+' 条链':r.entries+' 项'}}</span>
      <span class="line"><i :style="{width:r.last/40+'%'}"></i></span>
      <b>{{r.last}} 拍</b>
    </button>
  </div>
  <div class="answer" aria-live="polite">
    整批平均每拍 {{(6400/rec.last).toFixed(2)}} B。
    <span v-if="!chains">表项从分配到释放平均 {{rec.mean_occupancy_time}} 拍。</span>
    <span v-else>每个请求{{cap===100?'都能独立发出':'若有前驱，要等编号小 '+cap+' 的请求完成'}}。</span>
    <br>{{chains?'前 12':'后 10'}} 项的完成时刻<br>
    <span class="mono">{{(chains?rec.first:rec.last_ten).join(' · ')}}</span>
  </div>
</figure>
</template>
<style scoped>
.chains .band{width:100%;display:grid;grid-template-columns:4.8em 1fr 4.8em;gap:5px;text-align:left;align-items:center;margin-top:5px;font-size:13px;padding:6px}
.chains .band b{text-align:right}.line i{display:block;height:10px;background:var(--sel);border-radius:4px}
</style>
