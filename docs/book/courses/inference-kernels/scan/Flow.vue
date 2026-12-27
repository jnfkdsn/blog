<script setup>
import { ref } from 'vue'
import '../gpu/panels.css'
const selected=ref(1)
const states=['S₀','S₆₄','S₁₂₈','S₁₂₉']
const spans=['1–64','65–128','129']
</script>
<template>
<figure class="ker flow">
 <div class="panel">
  <div class="top">129 行切成三块<span class="label">选择要追踪的输出</span></div>
  <div class="options"><button v-for="(s,i) in spans" :key="i" :aria-pressed="selected===i" @click="selected=i">行 {{s}}</button></div>
  <div class="note">① 到 ③　各块独立准备</div>
  <div class="row"><span v-for="i in 3" :key="i" :class="{on:i-1<=selected}">U{{i-1}}，W{{i-1}}</span></div>
  <div class="note">④　一个状态切片依次经过三块</div>
  <div class="chain"><template v-for="(s,i) in states" :key="i"><i v-if="i">→</i><b :class="{on:i<=selected}">{{s}}</b></template></div>
  <div class="row"><span v-for="i in 3" :key="i" :class="{on:i-1===selected}">h{{i-1}}，Z{{i-1}}<br>↓</span></div>
  <div class="note">⑤　各块独立读出</div>
  <div class="row"><span v-for="(s,i) in spans" :key="i" :class="{on:i===selected}">行 {{s}}</span></div>
  <div class="answer" aria-live="polite">块 {{selected}} 读 h{{selected}} = {{states[selected]}} 的快照和本块的实际写入 Z{{selected}}。{{selected===2?'S₁₂₉ 另交给下一次调用。':'该块向后传递 '+states[selected+1]+'。'}}</div>
 </div>
 <figcaption>颜色标出所选输出依赖的块。箭头表示状态传递，省略查询、键与门的直接输入。输出内核在整个传播内核完成后启动。</figcaption>
</figure>
</template>
<style scoped>
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
.chain{display:flex;justify-content:space-between;align-items:center;margin:8px 0}
.chain b,.row span{background:var(--vp-c-bg-soft);padding:5px;border-radius:5px;text-align:center;font-size:13px}
.row .on,.chain .on{background:var(--tile);color:var(--ac);font-weight:600}
</style>
