<script setup>
import {ref} from 'vue'
import '../gpu/panels.css'
const ids=[3,0,2,3,0,4,3,4,3,0]
const t=ref(0)
const label=r=>'r'+r+' · x'+Math.floor(r/2)
</script>
<template>
<figure class="ker routes">
 <div class="panel">
  <div class="top">一行输入的两次分派<span class="label">按输入行追踪</span></div>
  <div class="options"><button v-for="i in 5" :key="i" @click="t=i-1" :aria-pressed="t===i-1">行 {{ i-1 }}</button></div>
  <div class="label">每位专家依次接收的分派与输入行</div>
  <div v-for="e in [0,1,2,3,4]" :key="e" class="bin">
   <b>专家 {{ e }}</b>
   <div><template v-for="(id,r) in ids" :key="r"><span v-if="id===e" :class="{hit:Math.floor(r/2)===t}">{{ label(r) }}</span></template>
   <small v-if="!ids.includes(e)">无输入</small></div>
  </div>
  <div class="answer" aria-live="polite">分派 {{ 2*t }} 选专家 {{ ids[2*t] }}，分派 {{ 2*t+1 }} 选专家 {{ ids[2*t+1] }}。两份输出分别乘以各自的系数，合成第 {{ t }} 行。</div>
 </div>
 <figcaption>相同的 x 表示读取同一行隐藏向量。每个 r 有自己的路由系数和中间结果。同一专家的各次分派共享投影矩阵。</figcaption>
</figure>
</template>
<style scoped>
.bin{display:grid;grid-template-columns:54px auto;align-items:center;gap:6px;padding:6px 0;border-bottom:1px solid var(--edge)}
.bin div{display:flex;flex-wrap:wrap;gap:4px}
.bin span{padding:2px 7px;border-radius:4px;background:var(--vp-c-bg-soft);font-size:13px}
.bin small{color:var(--hint)}
.bin span.hit{background:var(--tile);box-shadow:inset 0 0 0 1px var(--ac);color:var(--ac);font-weight:bold}
</style>
