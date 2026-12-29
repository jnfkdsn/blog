<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const axis = ref(0)
const cell = ref(1)
const i = computed(()=>Math.floor(cell.value/2))
const j = computed(()=>cell.value%2)
const pick=computed(()=>axis.value ? j.value : i.value)
const x=[1,3,5,9]
const v=[-2,-7]
</script>
<template>
<Panel title="选一个输出位置，切换广播轴">
  <div class="switches"><button v-for="(s,k) in ['每行加 v[i]','每列加 v[j]']" :key="k" @click="axis=k" :aria-pressed="axis===k">{{s}}</button></div>
  <div class="maps">
    <div><span class="sub">输出 Z</span><div class="grid">
      <button v-for="(n,k) in x" :key="k" :aria-pressed="cell===k" @click="cell=k" :aria-label="'位置 '+Math.floor(k/2)+','+k%2">{{n+v[axis?k%2:Math.floor(k/2)]}}</button>
    </div></div>
    <div class="arrow">←</div>
    <div><span class="sub">矩阵 X</span><div class="grid">
      <div v-for="(n,k) in x" :key="k" class="node" :class="{now:k===cell}">{{n}}</div>
    </div></div>
    <div class="arrow">+</div>
    <div><span class="sub">向量 v</span><div class="grid vector">
      <div v-for="(n,k) in v" :key="k" class="node" :class="{now:k===pick}">{{n}}</div>
    </div></div>
  </div>
  <div aria-live="polite">
    <div class="row"><span>迭代点</span><strong>({{i}}, {{j}})　→　{{x[cell]}} + ({{v[pick]}}) = {{x[cell]+v[pick]}}</strong></div>
    <div class="row"><span>向量地址</span><div>v[{{pick}}]　→　p + {{4*pick}} 字节</div></div>
    <div class="note">保持 i = {{i}}，让 j 从 0 走到 1。向量的字节偏移{{axis?'从 0 变成 4':'始终为 '+4*i}}。</div>
  </div>
</Panel>
</template>
<style scoped>
.maps {display:grid; grid-template-columns:2fr auto 2fr auto 1fr; gap:8px; align-items:center; margin-bottom:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-top:5px}
.vector{grid-template-columns:1fr}
.maps .node,.maps button{padding:7px 0;font-size:14px;line-height:1.6}
.maps .arrow{transform:none}
@media(max-width:480px){.maps,.grid{gap:4px}.maps .sub{font-size:.72rem}}
</style>
