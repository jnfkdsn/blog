<script setup>
import {ref,computed} from 'vue'
import './figures.css'
const len=ref(1608), fp=ref(false)
const step=computed(()=>fp.value?24:12)
const kv=computed(()=>step.value*len.value)
const conv=computed(()=>fp.value?1728:864)
const matrix=18432
const total=computed(()=>kv.value+conv.value+matrix)
const mib=x=>(x/1024).toFixed(3)+' MiB'
</script>
<template>
  <figure class="rec-figure">
    <strong>一个 Qwen3.5 文本前缀的三份历史</strong>
    <div class="controls">
      <button :aria-pressed="!fp" @click="fp=false">仅矩阵 FP32</button>
      <button :aria-pressed="fp" @click="fp=true">全部 FP32</button>
    </div>
    <label class="range">已输入 {{len}} 项，每项增加 {{step}} KiB
      <input type="range" min="1" max="8192" step="1" v-model.number="len">
    </label>
    <div class="controls">
      <button v-for="n in [10,1536,1608,8192]" :key="n" :aria-pressed="len===n" @click="len=n">{{n}}</button>
    </div>
    <div class="bar" aria-hidden="true">
      <div class="kv" :style="{width:100*kv/total+'%'}"></div>
      <div class="mem" :style="{width:100*matrix/total+'%'}"></div>
      <div class="conv" :style="{width:100*conv/total+'%'}"></div>
    </div>
    <div class="legend">
      <i class="kv"></i>常规 KV <span>{{mib(kv)}}</span>
      <i class="mem"></i>递推矩阵 <span>{{mib(matrix)}}</span>
      <i class="conv"></i>短卷积 <span>{{mib(conv)}}</span>
    </div>
    <div aria-live="polite" class="summary">
      <span class="readout">合计 {{mib(total)}}</span>，KV 占 {{(100*kv/total).toFixed(1)}}%
    </div>
    <figcaption>第一种设定的 KV 和卷积均为两字节。常规 KV 在 {{(matrix+conv)/step}} 项时与两份固定状态的合计一样大。条形表示比例，切换精度会改变总量。</figcaption>
  </figure>
</template>
<style scoped>
.bar{display:flex;height:22px;overflow:hidden;border-radius:4px;margin:.8rem auto}
.kv{background:#087f85}.mem{background:#7972dc}.conv{background:#d68e30}
.legend{display:grid;grid-template-columns:12px auto max-content;gap:.45rem;align-items:center}
i{width:11px;height:11px;border-radius:3px}
</style>
