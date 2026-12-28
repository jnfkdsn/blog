<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const c=ref(48),i=ref(0)
const cases=[[65,193],[9,17],[2,2]]
const pieces=computed(()=>cases[i.value].map(n=>Math.ceil(n/c.value)))
const total=computed(()=>pieces.value[0]+pieces.value[1])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">两个历史共用六个任务位置</div>
    <div class="controls"><button v-for="(pair,j) in cases" :key="j" :aria-pressed="j===i" type="button" @click="i=j;c=j?8:48">{{pair.join('、')}} 页</button></div>
    <label>每片最多 {{c}} 页，跨度 {{c*16}} 个位置<input min="8" max="193" type="range" v-model.number="c"></label>
    <div class="controls"><button v-for="k in [8,16,48,49]" :key="k" @click="c=k" :aria-pressed="k===c" type="button">{{k}} 页</button></div>
    <div class="canvas">
      <div class="slots">
        <span v-for="n in 6" :key="n" :class="n>total?'':n<=pieces[0]?'a':'b'">{{n>total?'空':n<=pieces[0]?'甲'+(n-1):'乙'+(n-1-pieces[0])}}</span>
      </div>
      <div v-if="total>6" class="warn">还有 {{total-6}} 项放不下</div>
      <div v-for="(p,j) in cases[i]" :key="j" class="meter">{{j?'乙':'甲'}} · {{pieces[j]}} 片，末片 {{p-(pieces[j]-1)*c}} 页</div>
    </div>
    <div aria-live="polite" class="result">{{pieces[0]}} + {{pieces[1]}} = {{total}} 个任务，{{total>6?'超过容量':total===6?'恰好占满':'有空位'}}。</div>
  </div>
  <figcaption>只列一个 KV 头，甲、乙分别表示请求 0 和 1。片号从 0 开始。图中允许试探不可行的方案，不会把超出容量的任务提交给设备。</figcaption>
</figure>
</template>

<style scoped>
.slots{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:3px;margin-bottom:9px}
.slots span{padding:12px 0;text-align:center;font-size:12px;border-radius:5px;background:var(--vp-c-bg)}
.slots span.a{background:var(--sel);color:var(--tone)}
.slots span.b{box-shadow:inset 0 -3px var(--alert)}
</style>
