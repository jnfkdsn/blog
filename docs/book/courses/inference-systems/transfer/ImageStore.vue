<script setup>
import {computed, ref} from 'vue'
import '../recovery/trace.css'
const ix=ref(1)
const shapes=[[8,12],[12,12],[8,18]]
const dims=computed(()=>shapes[ix.value])
const size=computed(()=>dims.value[0]*dims.value[1])
const span=computed(()=>Math.max(...dims.value))
const reuse=ref(true)
</script>
<template>
  <figure class="restore-fig">
    <strong>同一问题的视觉网格与主干状态</strong>
    <div class="opts">
      <button v-for="([h,w],i) in shapes" :key="i" :aria-pressed="ix===i" @click="ix=i">{{ h*32 }} × {{ w*32 }}</button>
    </div>
    <div class="opts">
      <button :aria-pressed="reuse" @click="reuse=true">复用特征</button>
      <button :aria-pressed="!reuse" @click="reuse=false">重新编码</button>
    </div>
    <div class="gridBox" aria-hidden="true">
      <div class="tiles" :style="{gridTemplateColumns:'repeat('+dims[1]+',1fr)', width:dims[1]/18*100+'%'}">
        <i v-for="n in size" :key="n" :class="reuse?'teal':'gold'"></i>
      </div>
    </div>
    <div class="center">{{ dims[0] }} 行 × {{ dims[1] }} 列 · {{ reuse?'取回 '+size*2+' KiB 特征':'编码 '+size*4+' 块像素' }}</div>
    <div class="note" aria-live="polite">
      主干 {{ size+26 }} 行 · 全注意力 KV {{ (size+26)*12 }} KiB<br>
      下一缓存下标 {{ size+26 }} · 旋转位置 {{ span+26 }}
    </div>
    <figcaption>每格代表合并后的一行。先切换方图和长条图，再切换是否命中。缓存的特征与图文主干的 KV 分开计量。</figcaption>
  </figure>
</template>
<style scoped>
.gridBox{max-width:286px;margin:auto;aspect-ratio:18/12;display:grid;place-items:center}
.tiles{display:grid;gap:2px}
.tiles i{display:block;aspect-ratio:1;border-radius:2px;border:1px solid currentColor}
.center{text-align:center;margin-top:.6em}
</style>
