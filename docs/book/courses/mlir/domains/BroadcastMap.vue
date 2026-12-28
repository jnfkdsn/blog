<script setup>
import {ref, computed} from 'vue'
const mode=ref(1), k=ref(5)
const i=computed(()=>Math.floor(k.value/3)), j=computed(()=>k.value%3)
const left=computed(()=>mode.value===2?[1,4]:[1,2,3,4,5,6])
const right=computed(()=>mode.value===0?[10,20,30,40,50,60]:[10,20,30])
const atA = t=>mode.value===2 ? Math.floor(t/3) : t
const atB = t=>mode.value===0 ? t : t%3
</script>

<template>
  <section class="bench device-plot domain" aria-label="迭代坐标到两个输入和一个目的位置的映射">
    <strong>选一格结果，沿映射找到两个加数</strong>
    <div class="bar"><button v-for="(name,n) in ['pair','bias','outer']" :key="name" :aria-pressed="mode===n" @click="mode=n">{{name}}</button></div>
    <div class="pair">
      <div>A · ({{i}}, {{mode===2?0:j}})
        <div class="cells" :style="{'--n':mode===2?1:3}"><span v-for="(v,n) in left" :key="n" :class="{on:n===atA(k)}">{{v}}</span></div>
      </div>
      <div>B · ({{mode===0?i:0}}, {{j}})
        <div class="cells"><span v-for="(v,n) in right" :key="n" :class="{on:n===atB(k)}">{{v}}</span></div>
      </div>
    </div>
    <div class="cap"><span>结果 C</span><small>行列均从 0 开始</small></div>
    <div class="cells"><button v-for="n in 6" :key="n" :aria-pressed="n===k+1" @click="k=n-1">{{left[atA(n-1)]+right[atB(n-1)]}}</button></div>
    <div class="result" aria-live="polite">C[{{i}}, {{j}}] = {{left[atA(k)]}} + {{right[atB(k)]}} = <b>{{left[atA(k)]+right[atB(k)]}}</b>。{{mode===0?'两个输入都沿行、列变化。':mode===1?'上下移动，B 的行下标保持为 0。':'沿行向右移动，A 的列下标保持为 0。'}}</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
