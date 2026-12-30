<script setup>
import { computed, ref } from 'vue'
import Diagram from '../planning/Diagram.vue'
const shapes=[[2,3],[1,3],[3,1]]
const n=ref(0), changed=ref(false)
const dims=computed(()=>shapes[n.value])
const offsets=computed(()=>{
  const [a,b]=dims.value
  return Array.from({length:a*b},(_,i)=>Math.floor(i/a)+i%a*b)
})
const copy=computed(()=>offsets.value.some((x,i)=>x!==i))
</script>
<template>
  <Diagram title="逻辑访问次序与底层位置">
    <div class="switches">
      <button v-for="(s,i) in shapes" :key="i" :aria-pressed="i===n" @click="n=i">W 为 {{s.join(' × ')}}</button>
    </div>
    <div class="row"><span>原存储</span><div class="spots"><b v-for="(_,i) in offsets" :key="i" :class="{mark:i===0}">{{i}}</b></div></div>
    <div class="row"><span>转置后读</span><div class="spots"><b v-for="i in offsets" :key="i" :class="{mark:i===0}">{{i}}</b></div></div>
    <div class="sub">数字是元素偏移。转置形状 {{dims[1]}} × {{dims[0]}}，步长 (1, {{dims[1]}})。</div>
    <div class="switches"><button :aria-pressed="changed" @click="changed=!changed">{{changed?'恢复初值':'准备好 p 和 q 后，把 w[0,0] 写成 1'}}</button></div>
    <div class="note" aria-live="polite">{{copy?'需要重新排列，p 另占空间。':'原位置已经连续，p 仍引用原数组。'}}写入位置的值为 {{+changed}}，p 中是 {{!copy && changed?1:0}}，显式复制的 q 中是 0。</div>
  </Diagram>
</template>
<style scoped>
.spots {display:flex;gap:4px;}
.spots b {text-align:center; flex:1; border:1px solid var(--art-line);border-radius:5px;}
</style>
