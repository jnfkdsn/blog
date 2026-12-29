<script setup>
import { ref } from 'vue'
import Panel from './Diagram.vue'
const selected=ref(2)
const block = Array.from({length:16},(_,k)=>{
  const i=2*Math.floor(k/8)+Math.floor(k/2)%2
  const j=2*(Math.floor(k/4)%2)+k%2
  return i<3&&j<3?i*3+j:-1
})
function name(k){return k<0?'填充':String(Math.floor(k/3))+','+k%3}
</script>

<template>
  <Panel title="同一元素在行优先与分块数组中的偏移">
    <div class="sub">选择 3 × 3 矩阵的逻辑坐标。格内第二行是行优先偏移。</div>
    <div class="boxes" style="--cols:3">
      <button v-for="k in 9" :key="k" :aria-pressed="k-1===selected" @click="selected=k-1">{{name(k-1)}}<small class="sub">+{{k-1}}</small></button>
    </div>
    <div>打包数组，每行列出一个块的四个位置</div>
    <div class="boxes" style="--cols:4">
      <span v-for="(v,i) in block" :key="i" class="node" :class="{now:v===selected,faint:v<0}">{{ name(v) }}<small class="sub">+{{i}}</small></span>
    </div>
    <div class="note" aria-live="polite">坐标 ({{name(selected)}}) 从偏移 {{selected}} 移到 {{block.indexOf(selected)}}。{{block.indexOf(selected)===selected?'这一项恰好不动。':'仍按原偏移取数会遇到 '+(block[selected]<0?'填充':'坐标 ('+name(block[selected])+')')+'。'}}</div>
  </Panel>
</template>
