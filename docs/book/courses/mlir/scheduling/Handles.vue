<script setup>
import { computed, ref } from 'vue'
const stage=ref(1)
const table=computed(()=>[
 ['%root','模块','保留'],
 ['%consumer','原 generic','被消耗'],
 ['%alias','同一个 generic','别名失效'],
 ['%child','原区域内的 muli','随父操作失效'],
 ['%local','未定义','新 generic']
])
</script>

<template>
  <section class="bench" aria-label="从三个旧句柄看消耗的作用范围">
    <strong>从三个旧句柄看消耗的作用范围</strong>
    <div class="bar"><button v-for="(n,i) in ['分块之前','分块以后']" :key="n" :aria-pressed="stage===i" @click="stage=i">{{n}}</button></div>
    <div v-for="([k,a,b],i) in table" :key="k" class="pair" :class="stage&&i>0&&i<4?'warn':!stage&&i===4?'':'pick'">
      <span class="mono">{{k}}</span><span>{{stage?b:a}}</span>
    </div><div class="result" aria-live="polite">{{stage?'打印 %local 能找到局部计算。原来的三个匹配结果都不能再读。':'%consumer 与 %alias 两个名字指向同一操作。%child 指向它里面的乘法。'}}</div>
  </section>
</template>

<style scoped>
@import './board.css';
.pair{display:grid;grid-template-columns:minmax(6.6rem,1fr) 1.4fr;gap:.4rem;align-items:center;border-radius:5px;margin:.3rem 0;padding:.35rem .5rem}
</style>
