<script setup>
import { computed, ref } from 'vue'
const i=ref(2), j=ref(2)
const src=computed(()=>7*(i.value-1)+j.value+1)
const dst=computed(()=>7*i.value+j.value)
const external=computed(()=>i.value===1||j.value===5)
</script>

<template>
  <section class="bench" aria-label="给一次读找到写者">
    <strong>给一次读找到写者</strong>
    <div class="bar"><label>行 {{i}} <input type="range" min="1" max="4" v-model.number="i"></label>
      <label>列 {{j}} <input type="range" min="0" max="5" v-model.number="j"></label></div>
    <div class="gridbox" style="--cols:7">
      <span v-for="p in 35" :key="p" :class="p-1===dst?'pick':p-1===src?'warn':p<8||p%7===0?'muted':''">{{p-1===dst?'读':p-1===src?(external?'初':'写'):p<8||p%7===0?'·':'○'}}</span>
    </div>
    <small>每格代表相应坐标。○ 属于更新域，· 是只读边界。</small>
    <div class="result" aria-live="polite">点 ({{i}},{{j}}) 读 ({{i-1}},{{j+1}})。{{external?'这个位置从未写入，取输入值。':'上一次写来自前一行，存在距离为 (1,−1) 的边。'}}</div>
  </section>
</template>

<style scoped>
@import './board.css';

</style>
