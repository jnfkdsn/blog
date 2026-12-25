<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const number=ref(false)
const part=ref(false)
const safe=computed(()=> number.value?12:part.value?11:8)
const len=computed(()=>number.value?18:15)
</script>

<template>
  <figure class="restore-fig">
    <strong>同一份工具结果的两种写入格式</strong>
    <div class="opts"><button :aria-pressed="!number" @click="number=false">只写状态</button><button :aria-pressed="number" @click="number=true">带订单号</button></div>
    <div>旧末页 · 下标 8 至 11</div>
    <div class="cells"><span class="teal">换行</span><span class="teal">Result</span><span class="teal">:</span><span :class="number?'teal':'gold'">␠</span></div>
    <div>重新编码后 · 同样四个位置</div>
    <div class="cells"><span class="teal">换行</span><span class="teal">Result</span><span class="teal">:</span><span :class="number?'teal':'gold'">{{number?'␠':'␠accepted'}}</span></div>
    <div>下标 11 的编号 {{number?'仍为 220':'变为 11666'}}。</div>
    <div class="opts"><button :aria-pressed="!part" @click="part=false">只取整页</button><button :aria-pressed="part" @click="part=true">允许部分尾页</button></div>
    <div class="slots"><div v-for="pg in Math.ceil(len/4)" :key="pg"><span v-for="i in 4" :key="i" :class="(pg-1)*4+i<=safe?'teal':(pg-1)*4+i<=len?'blue':''">{{(pg-1)*4+i<=len? (pg-1)*4+i-1:'·'}}</span></div></div>
    <div class="note" aria-live="polite">公共前缀 {{number?12:11}} 项，复用 {{safe}} 项，重算或新增 {{len-safe}} 项。</div>
    <figcaption>下图每组四格是一页。绿色沿用已有 KV，蓝色重新计算。切换到带编号的格式时，数字 1 从位置 12 开始。</figcaption>
  </figure>
</template>

<style scoped>
.cells{grid-template-columns:1fr 1.2fr .5fr 1.75fr;font-size:clamp(.7rem,3vw,.88rem)}
.slots{display:flex;flex-wrap:wrap;gap:.3rem}
.slots>div{display:flex;gap:2px;border:1px solid var(--vp-c-divider);padding:.14rem;border-radius:.32rem}
.slots span{width:1.35rem;font-size:.77rem;text-align:center;padding:.32rem 0}
</style>
