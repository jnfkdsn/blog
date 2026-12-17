<script setup>
import {computed, ref} from 'vue'
import '../performance/panels.css'
const cases = [
  ['128 项',128,128,127],['129 项',129,129,128],
  ['改问周六',129,123,128],['续写并给位置 64 计分',129,129,63]
]
const index=ref(0)
const current=computed(()=>cases[index.value])
const kept=computed(()=>Math.floor(Math.min(current.value[2],current.value[3])/16)*16)
</script>

<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(c,i) in cases" :key="i" @click="index=i" :aria-pressed="index===i">{{ c[0] }}</button>
      </div>
      <div class="line"><span>编号匹配 {{ current[2] }} 项</span><span>最早需要第 {{ current[3] }} 行</span></div>
      <div class="track" aria-hidden="true">
        <span v-for="p in Math.ceil(current[1]/16)" :key="p" :class="{kept:p*16<=kept}"
          :style="{flex:Math.min(16,current[1]-(p-1)*16)+' 1 0%'}" />
      </div>
      <div class="line"><span>复用 [0, {{ kept }})</span><span>重算 [{{ kept }}, {{ current[1] }})</span></div>
      <output>接上 {{ kept/16 }} 个满页，重算 {{ current[1]-kept }} 行。</output>
    </div>
    <figcaption>每段最多 16 项，宽度按有效长度绘制。绿色表示直接复用，橙色表示本轮输入。各行都从 0 开始编号。</figcaption>
  </figure>
</template>
<style scoped>
.track{display:flex;gap:2px;border-radius:3px;overflow:hidden;margin:16px 0}
.track span{height:26px;background:#ce7123}
.track .kept{background:#158269}
</style>
