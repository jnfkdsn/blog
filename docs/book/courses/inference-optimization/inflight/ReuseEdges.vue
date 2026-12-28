<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const mode=ref(0)
const order=computed(()=>["H0 H1 C0 H2 C1 D0 C2 D1 D2","H0 H1 H2 C0 C1 D0 C2 D1 D2","H0 C0 H1 C1 H2 C2 D0 D1 D2"][mode.value].split(" "))
const clash=computed(()=>[[],["H2","C0"],["C2","D0"]][mode.value])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一份输入或输出，哪次写入越过了旧读者？</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['保留等待','上传不等旧计算','计算不等旧下载']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div v-for="(op,i) in ['H','C','D']" :key="op" class="row">
     <span v-for="(x,j) in order" :key="j" :class="{used:x[0]===op, warn:x[0]===op&&clash.includes(x)}">{{x[0]===op?x:'·'}}</span>
    </div>
    <div class="result" aria-live="polite">{{['C0 读后 H2 才写，D0 读后 C2 才写。下载得到 0、1、2。','H2 先写入了 2，C0 用它代替输入 0。下载得到 2、1、2。','C0 计算无误，但 C2 在 D0 读取前改写了输出。下载得到 2、1、2。'][mode]}}</div>
  </div>
  <figcaption>从左向右是允许发生的一种完成次序。每列只有一个操作，三行分别是上传、计算、下载。</figcaption>
</figure>
</template>

<style scoped>
.row{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:2px;margin:3px 0;text-align:center;font-size:12px}.row span{padding:6px 0;border-radius:4px;background:var(--box)}.row .used{background:var(--sel);font-weight:600}.row .warn{outline:1px dashed currentColor}
</style>
