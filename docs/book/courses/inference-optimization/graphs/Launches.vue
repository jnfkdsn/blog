<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import modes from '../../../../../examples/inference-optimization/results/graphs/modes.json'
const c=ref(false), g=ref(true), cut=ref(false)
const key=computed(()=>cut.value?'pieces':c.value?(g.value?'both':'compiled'):g.value?'graph':'eager')
const t=computed(()=>modes.data.traces[key.value])
const events=computed(()=>[
 ['图启动',t.value.runtime.filter(n=>n==='cudaGraphLaunch').length],
 ['Runtime 单核启动',t.value.runtime.filter(n=>n.startsWith('cudaLaunchKernel')).length],
 ['Driver 单核启动',t.value.driver.length],
 ['异步复制',t.value.runtime.filter(n=>n==='cudaMemcpyAsync').length]
])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">一份输入，五种设备提交路径</div>
    <div class="controls"><button @click="if(cut){cut=false;c=true;g=false}else c=!c" :aria-pressed="!cut&&c">Inductor {{!cut&&c?'开':'关'}}</button>
    <button @click="if(cut){cut=false;c=false;g=true}else g=!g" :aria-pressed="!cut&&g">整图重放 {{!cut&&g?'开':'关'}}</button>
    <button @click="cut=!cut" :aria-pressed="cut">单独看分段</button></div>
    <div aria-live="polite">
      <div class="readout"><b>主机记录 · {{key}}</b><span>每次调用</span></div>
      <div v-for="[n,v] in events" :key="n" class="stat">
        <span>{{n}}</span><div class="lane"><i :style="{width:v*10+'%'}"></i></div><b>{{v}}</b>
      </div>
      <div class="readout"><b>设备内核</b><strong>{{t.kernels.length}} 个</strong></div>
      <div class="blocks"><span v-for="(k,i) in t.kernels" :key="i" :title="k.name" :class="{mm:i===t.kernels.length-1}">{{i+1}}</span></div>
      <div class="note">首个内核 · {{t.kernels[0].name}}</div>
    </div>
  </div>
  <figcaption>整图与编译分别切换。分段是另一个逐算子方案。设备条带一格一个内核，末格为词表投影，格宽不表示时长。</figcaption>
</figure>
</template>

<style scoped>
.blocks,.stat{display:grid;align-items:center;gap:5px}.stat{grid-template-columns:132px 1fr 14px}.blocks{grid-template-columns:repeat(10,1fr);gap:3px}.blocks span{text-align:center;background:var(--sel);color:var(--tone);border-radius:3px}.blocks .mm{background:var(--box);color:var(--alert)}
</style>
