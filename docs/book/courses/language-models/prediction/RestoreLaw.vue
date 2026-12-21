<script setup>
import {computed, ref} from 'vue'
import '../experts/figures.css'
const pairs = ['雨了','雨止','雪了','雪止']
const methods = [
  {label:'同时填入', n:[20,4,10,2], note:'两处各抽一次，互相还看不到对方的结果。'},
  {label:'先左后右', n:[18,6,12,0], note:'先抽雨或雪。若是雪，右侧必须是了。'},
  {label:'先右后左', n:[18,6,12,0], note:'先抽了或止。若是止，左侧必须是雨。'},
  {label:'按置信度', n:[21,1,14,0], note:'先抽两个候选。右侧的了总会保留，止总要重猜。'}
]
const index = ref(0)
const method = computed(()=>methods[index.value])
const raw = methods[1].n
const distance = computed(()=>raw.reduce((s,v,i)=>s+Math.abs(v-method.value.n[i]),0)/2)
</script>

<template>
  <figure class="exp-figure law">
    <strong>同一个准确预测器，四种恢复方法</strong>
    <div class="controls">
      <button v-for="(m,i) in methods" :key="i" :aria-pressed="i===index" @click="index=i">{{m.label}}</button>
    </div>
    <div class="key">每 36 份概率质量中，<b>灰色为原表</b>，<b class="ink">彩色为生成结果</b></div>
    <div v-for="(pair,i) in pairs" :key="pair" class="entry">
      <strong>{{pair}}</strong>
      <div>
        <div class="track"><div :style="{width:raw[i]/36*100+'%'}"/></div>
        <div class="track new"><div :style="{width:method.n[i]/36*100+'%'}"/></div>
      </div>
      <div class="numbers">{{raw[i]}} → <b class="ink">{{method.n[i]}}</b></div>
    </div>
    <div class="summary" aria-live="polite">总变差 {{distance}}/36。{{method.note}}</div>
    <figcaption>{{index===0?'同时填入只抽一轮，两项候选都直接写入。':'两轮法只把第一轮留下的一项作为下一轮的条件。'}}按置信度时，比较的是各自抽中的字在本位置的概率。</figcaption>
  </figure>
</template>

<style scoped>
.law .entry {display:grid;grid-template-columns:2.2rem 1fr 4.2rem;align-items:center;gap:.3rem;margin:.8rem 0}
.law .numbers {text-align:right}
.law .track {background:var(--vp-c-bg);height:.65rem;border-radius:.2rem;margin:.22rem 0}
.law .track>div {height:100%;border-radius:.2rem;background:var(--vp-c-text-3)}
.law .new>div {background:var(--vp-c-brand-1)}
.law .ink {color:var(--vp-c-brand-1)}
.law .key {font-size:.85rem}
</style>
