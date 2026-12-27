<script setup>
import { ref, computed } from 'vue'
const mode=ref(1)
const writes=ref(9)
const second=computed(()=>mode.value===1?writes.value:3)
const choices=['传两个缓冲区','传同一个缓冲区','同一块，改写 p[1]']
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button v-for="(name,i) in choices" :key="name" :aria-pressed="mode===i" @click="mode=i">{{name}}</button>
    </div>
    <div class="bar">写入值
      <button v-for="n in [9,3]" :key="n" :aria-pressed="writes===n" @click="writes=n">{{n}}</button>
    </div>
    <div class="flow" aria-live="polite">
      <div>第一次加载<br><b>a = 3</b></div>
      <div>写入<br><b>{{['q[0]','p[0]','p[1]'][mode]}} ← {{writes}}</b></div>
      <div>再次加载 p[0]<br><b>b = {{second}}</b></div>
    </div>
    <div class="result">原函数返回 {{3+second}}，若复用 a 则返回 6。{{mode===1?(writes===9?'复用使返回值改变。':'写入恰好没有改值。试试写入 9。'):'写入不碰 p[0]。'}}</div>
    <small>前两种选择对应同一份 @args 的实参。第三种换成 @other_index 的程序。</small>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
