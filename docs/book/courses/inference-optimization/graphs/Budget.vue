<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const overlap=ref(false), keep=ref(true)
const rows=computed(()=>[
 ['A 临时',1,2],['A 输出',2,keep.value?4:2],
 ['B 临时',overlap.value?1:3,overlap.value?2:4],
 ['B 输出',overlap.value?2:4,4]
])
const bytes=computed(()=>[1,2,3,4].map(t=>4*rows.value.filter(([,a,b])=>a<=t&&t<=b).length))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">哪些值必须同时存在</div>
    <div class="controls">
      <button :aria-pressed="!overlap" @click="overlap=false">先 A 后 B</button>
      <button :aria-pressed="overlap" @click="overlap=true">两次乘法重叠</button>
    </div>
    <div class="controls">
      <button :aria-pressed="keep" @click="keep=true">两份输出都保留</button>
      <button :aria-pressed="!keep" @click="keep=false">A 算完即弃</button>
    </div>
    <div aria-live="polite">
      <div class="life"><b>时间 →</b><small v-for="(t,i) in (overlap?['加法','乘法','等待','交付']:['A 加','A 乘','B 加','B 乘'])" :key="i">{{t}}</small></div>
      <div class="life" v-for="[name,l,r] in rows" :key="name"><span>{{name}}</span><div v-for="i in 4" :key="i" :class="{exists:i>=l&&i&lt;=r}">{{i>=l&&i&lt;=r?'4':'·'}}</div></div>
      <div class="life"><b>MiB</b><b v-for="(v,i) in bytes" :key="i">{{v}}</b></div>
      <div class="result">同时活跃的峰值为 {{Math.max(...bytes)}} MiB，未计外部输入、对齐与分配器预留。</div>
    </div>
  </div>
  <figcaption>假定乘法需要独立的输入与输出，按逻辑阶段推演。重叠与提前丢弃都需要重新安排存储，切换选项只改模型，不改已经捕获的程序。</figcaption>
</figure>
</template>

<style scoped>
.life{display:grid;grid-template-columns:60px repeat(4,minmax(0,1fr));text-align:center;gap:3px;margin-top:4px}.life small{font-size:12px}.life div{background:var(--box);border-radius:3px}.life .exists{background:var(--sel);color:var(--tone);font-weight:bold}
</style>
