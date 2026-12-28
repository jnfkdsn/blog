<script setup>
import { ref } from 'vue'
const a = ref(true), b = ref(false), who = ref(0)
const names = ['A','B','外部的 C']
</script>

<template>
  <section class="bench" aria-label="块出口的两个候选与一个保留项">
    <strong>块出口的两个候选与一个保留项</strong>
    <small>A、B、C 来自三次不同的分配。选择 r 来自哪里。</small>
    <div class="bar"><button v-for="(name,k) in names" :key="k" :aria-pressed="k===who" @click="who=k">{{name}}</button></div>
    <div class="bar">
      <label><input type="checkbox" v-model="a">负责 A</label>
      <label><input type="checkbox" v-model="b">负责 B</label>
    </div>
    <div class="flow"><div v-for="(own,k) in [a,b]" :key="k">{{names[k]}} 的基底<br>
      <b>{{!own?'没有责任':who===k?'交给后继':'在此释放'}}</b>
    </div></div>
    <div class="result" aria-live="polite">r 来自{{names[who]}}，传出 <b>{{[a,b,false][who] ? '真':'假'}}</b>。保留项此刻仍然可访问。</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
