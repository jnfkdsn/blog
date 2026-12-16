<script setup>
import {ref,computed} from 'vue'
const g=ref(2),t=ref(4096),bytes=ref(2)
const size=computed(()=>2*24*g.value*64*bytes.value)
const format=n=>n.toLocaleString('en-US',{maximumFractionDigits:3})
</script>
<template>
<figure class="lm-fig history-cost">
  <div class="choices">可见位置
    <button v-for="n in [512,4096,32768]" :key="n" :aria-pressed="t===n" @click="t=n">{{n}}</button>
  </div>
  <div class="choices">KV 头数
    <button v-for="n in [1,2,7,14]" :key="n" :aria-pressed="g===n" @click="g=n">{{n}}</button>
  </div>
  <div class="choices">元素字节
    <button v-for="n in [2,4]" :key="n" :aria-pressed="bytes===n" @click="bytes=n">{{n}}</button>
  </div>
  <div class="band" aria-live="polite">
    <div>全部历史 <b>{{format(t*size/1048576)}} MiB</b></div>
    <span class="linebar"><i :style="{width:g*100/14+'%'}"></i></span>
    <div>本步点积 <b>{{format(14*t*24)}} 次</b></div>
    <span class="linebar dots"><i style="width:100%"></i></span>
    <div class="answer">每位置新增 {{size/1024}} KiB。点积数不随 KV 头数改变。</div>
  </div>
  <figcaption>单条序列一次新增一个位置，可见列包括自己。两条横线各自以同长度、同精度的 14 个 KV 头为满格。仅 2 个 KV 头是本检查点的配置。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.band div:not(.answer){display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px}
.band .linebar{height:10px;margin:5px 0 12px}
.band .dots i{background:var(--blue)}
</style>
