<script setup>
import {ref} from 'vue'
import './diagrams.css'
const mode=ref(0)
const messages=['结果编号写好后才能复制，复制完成后主机才读取。两处顺序都由事件保证。',
 '缺少复制流对 ready 的等待。即使主机等到复制完成，复制拿到的也可能是旧编号。',
 '主机只等 ready。计算流已经产出编号，并不保证复制流已把它们传回。',
 '两次等待都保留，但下一位写者只等到 ready 就动笔。复制源仍可能在传输结束前被改写。']
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">从产生编号到主机可读，哪条边断了</div>
  <div class="controls"><button v-for="(t,i) in ['正常执行','删掉流等待','主机等错事件','提前复用源']" :aria-pressed="mode===i" @click="mode=i">{{t}}</button></div>
  <div class="canvas">
   <div class="stage"><b>流 13</b><span>写入 picked → 记录 ready</span></div>
   <div class="edge" :class="mode===1?'warn':'accent'">{{mode===1?'× 没有跨流依赖':'↓ 流 21 等待 ready'}}</div>
   <div v-if="mode===3" class="warn">另一写者也等待 ready，随后覆盖 picked</div>
   <div class="stage"><b>流 21</b><span>复制到 host → 记录 copied</span></div>
   <div class="edge" :class="mode===2?'warn':'accent'">{{mode===2?'× 主机只等了 ready':'↓ 主机等待 copied'}}</div>
   <div class="stage"><b>主机</b><span>读取 host → 按请求交付</span></div>
  </div>
  <div class="result" aria-live="polite">{{messages[mode]}}</div>
 </div>
 <figcaption>只有正常执行来自实测。其他三种改动用于分析缺失的保证，没有通过制造真实设备数据竞争来推断出错频率。</figcaption>
</figure>
</template>
<style scoped>
.stage{display:grid;grid-template-columns:3.4em auto;gap:6px;align-items:center;border-radius:5px;background:var(--vp-c-bg);padding:8px}
.edge{padding:7px 0 7px 1em}
.warn{margin:4px 0}
</style>
