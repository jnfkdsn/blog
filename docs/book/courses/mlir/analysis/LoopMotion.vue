<script setup>
import { ref, computed } from 'vue'
const k = ref(0)
const examples = [[0,0],[1,2],[3,2]]
const n = computed(() => examples[k.value][0])
const events = computed(() => '[' + Array(n.value).fill(4).join(', ') + ']')
</script>

<template>
  <section class="bench">
    <small>固定 x = 6，切换随书程序的实测输入</small>
    <div class="bar"><button v-for="([t,d],i) in examples" :key="t" :aria-pressed="k===i" @click="k=i">n = {{t}}，d = {{d}}</button></div>
    <div class="flow">
      <div>循环之前<br><b>a = 8，q = 4</b><br><small>两条操作各执行一次</small></div>
      <div>循环之内<br><b>{{n?'u = 3，传出 4':'没有执行'}}</b><br><small>动态除法和调用各执行 {{n}} 次</small></div>
    </div>
    <div class="result" aria-live="polite">两版均返回 {{n*7}}，事件为 {{events}}。<br>{{n?'若把调用挪到循环之前，本次会记录一次 4。':'若把 u 也挪出去，将新增除零。此错误版本只作推演。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
