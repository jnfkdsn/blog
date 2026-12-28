<script setup>
import { ref, computed } from 'vue'
const writable=ref(true), old=ref(false), fill=ref(false)
const allocate=computed(()=>!writable.value || old.value)
const copy=computed(()=>allocate.value && !fill.value)
</script>

<template>
  <section class="bench" aria-label="沿 X 的四格检查写入前需要的内容">
    <strong>沿 X 的四格检查写入前需要的内容</strong>
    <div class="bar">
      <label><input type="checkbox" v-model="writable">X 可写</label>
      <label><input type="checkbox" v-model="old">保留旧读</label>
    </div>
    <div class="bar">
      <button :aria-pressed="!fill" @click="fill=false">局部更新</button>
      <button :aria-pressed="fill" @click="fill=true">全部填充</button>
    </div>
    <div class="flow">
      <div>目的地<br><b>{{allocate?'新缓冲':'复用 X'}}</b><small>{{!writable?'未取得写许可':old?'必须保留 X[0]':'没有冲突'}}</small></div>
      <div>写入前<br><b>{{copy?'复制 X':fill?'无须初值':'已有 X'}}</b><small>{{fill?'四项全部覆盖':'第 1 到 3 格沿用原值'}}</small></div>
    </div>
    <div class="result" aria-live="polite">分配 <b>{{Number(allocate)}}</b> 次，复制 <b>{{Number(copy)}}</b> 次。<br>Y = {{fill?'[9,9,9,9]':'[9,4,6,8]'}}{{old?'，另交付旧值 2。':'。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
