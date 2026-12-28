<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const n=ref(32), all=ref(true)
const h=computed(()=>16*Math.floor(Math.min(n.value-1,all.value?n.value:16)/16))
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">从最长匹配到真正能跳过的整页</div>
    <div class="controls"><button :aria-pressed="all" @click="all=true">全部匹配</button><button :aria-pressed="!all" @click="all=false">仅首 16 项匹配</button></div>
    <label>提示长度 {{n}}<input type="range" min="17" max="65" v-model.number="n"></label>
    <div v-for="j in Math.ceil(n/16)" :key="j" class="smallrow">
      <span>第 {{j}} 页</span>
      <div class="track"><i :class="{gold:j*16>h}" :style="{width:Math.min(16,n-16*(j-1))*6.25+'%'}" /></div>
      <span>{{j*16<=h?'读取缓存':'执行查询'}}</span>
    </div>
    <div class="result" aria-live="polite">跳过 {{h}} 项，计算 {{n-h}} 行。仍有 {{h*(n-h)}} 对跨前缀依赖。</div>
  </div>
  <figcaption>同一序列的逻辑页。每页十六项，允许整页复用，但最后一个位置仍要经过模型。</figcaption>
</figure>
</template>
