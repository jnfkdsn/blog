<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const n=ref(5)
const w=computed(()=>4*Math.floor(n.value/4))
</script>

<template>
  <Panel title="两行输出有多少组能走四路循环">
    <div class="rail">列数
      <button v-for="i in [2,3,4,5,7,8,9]" :key="i" :aria-pressed="n===i" @click="n=i">{{i}}</button>
    </div>
    <div v-for="i in 2" :key="i" class="boxes" :style="{'--cols':n}">
      <span v-for="j in n" :key="j" class="node" :class="{now:j<=w}">{{j<=w?Math.ceil(j/4):'单'}}</span>
    </div>
    <div class="note" aria-live="polite">完整组 {{w/2}} 个，另有 {{2*(n-w)}} 个单列结果。每行独立从第 1 组编号。{{w===0?'组循环未进入。':''}}</div>
  </Panel>
</template>
