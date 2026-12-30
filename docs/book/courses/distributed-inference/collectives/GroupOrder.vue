<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const flip=ref(true)
const plans=computed(()=>['AB',flip.value?'BA':'AB'])
</script>
<template>
  <figure class="di" data-demo="GroupOrder">
<div class="choose"><button :aria-pressed="flip" @click="flip=true">秩 1 先进入 B</button><button :aria-pressed="!flip" @click="flip=false">秩 1 先进入 A</button></div>
<div v-for="(row,r) in plans" :key="r" class="flow">秩 {{r}}
<span :class="flip?'mark':'pick'">{{row[0]}} · 0</span><b>→</b><span :class="{pick:!flip}">{{row[1]}} · 0</span>
</div>
<div class="state">{{flip?'A 等秩 1，而秩 1 等 B。B 等秩 0，而秩 0 等 A。':'A 收齐 1 和 2，返回 3。接着 B 收齐 10 和 11，返回 21。'}}</div>
<div class="readout" aria-live="polite">{{flip?'第二次调用都无法到达':'两次调用依序完成'}}。两组各有一次计划中的求和。</div>
<figcaption>箭头表示左侧成功返回后才进入右侧。A · 0 与 B · 0 分别是两个组自己的第 0 次操作。</figcaption>
  </figure>
</template>
