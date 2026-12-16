<script setup>
import {ref,computed} from 'vue'
const g=ref(2),t=ref(4096),bytes=ref(2)
const byLength=ref(false)
const size=computed(()=>2*24*g.value*64*bytes.value)
const fullLength=computed(()=>byLength.value?32768:t.value)
const fullHeads=computed(()=>byLength.value?g.value:14)
const maxMiB=computed(()=>2*24*fullHeads.value*64*bytes.value*fullLength.value/1048576)
const ratio=computed(()=>t.value/fullLength.value)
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
  <div class="choices" role="group" aria-label="横条刻度">刻度
    <button :aria-pressed="!byLength" @click="byLength=false">比头数</button>
    <button :aria-pressed="byLength" @click="byLength=true">比长度</button>
  </div>
  <div class="band" aria-live="polite">
    <p class="scale">{{byLength?'32,768 个可见位置':'同长度的 14 个 KV 头'}}为满格</p>
    <div>全部历史 <b>{{format(t*size/1048576)}} MiB</b></div>
    <span class="linebar"><i :style="{width:ratio*g/fullHeads*100+'%'}"></i></span>
    <small>满格 {{format(maxMiB)}} MiB</small>
    <div>本步点积 <b>{{format(14*t*24)}} 次</b></div>
    <span class="linebar dots"><i :style="{width:ratio*100+'%'}"></i></span>
    <small>满格 {{format(14*fullLength*24)}} 次</small>
    <div class="answer">每位置新增 {{size/1024}} KiB。点积数不随 KV 头数改变。</div>
  </div>
  <figcaption>一次只新增一个位置，可见列包括自己。比头数时保持长度和精度，改变 KV 头数。比长度时保持头数和精度，改变可见位置数。真实模型有 2 个 KV 头。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.band div:not(.answer){display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px}
.history-cost .band .scale{color:var(--quiet);font-size:.9em;margin:0 0 10px}
.band .linebar{height:10px;margin:5px 0 2px}
.band small{display:block;text-align:right;color:var(--quiet);margin-bottom:10px}
.band .dots i{background:var(--blue)}
</style>
