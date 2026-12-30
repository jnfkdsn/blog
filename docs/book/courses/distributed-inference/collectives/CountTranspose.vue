<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const mx=[[1,2,0,0],[0,1,3,0],[0,0,0,0],[1,0,1,0]]
const d=ref(2)
const offsets=computed(()=>mx.reduce((a,row)=>[...a,a.at(-1)+row[d.value]],[0]))
</script>
<template>
  <figure class="di" data-demo="CountTranspose">
<div class="choose"><button v-for="(_,j) in mx" :key="j" :aria-pressed="d===j" @click="d=j">目的 {{j}}</button></div>
<div class="counts">
<span class="dim">发＼收</span><b v-for="(_,j) in mx" :key="j" :class="{hot:j===d}">{{j}}</b>
<template v-for="(row,i) in mx" :key="'r'+i"><b class="dim">{{i}}</b><span v-for="(n,j) in row" :key="j" :class="{hot:d===j,target:i===j&&d===i}">{{n}}</span></template>
</div>
<div class="state">接收缓冲 · 每格一行
<div class="flow"><template v-for="(row,i) in mx" :key="i"><span v-for="k in row[d]" :key="k" :class="i===d?'mark':'pick'">{{i}} → {{d}} · {{k-1}}</span></template><b v-if="!offsets.at(-1)">空缓冲区</b></div></div>
<div class="readout" aria-live="polite">秩 {{d}} 发出 {{mx[d].reduce((a,b)=>a+b,0)}} 行，收到 {{offsets.at(-1)}} 行。接收段边界为 [{{offsets.join(', ')}}]。</div>
<figcaption>计数包含本地段。橙色标出所选列的本地项，缓冲区按来源秩递增排放。</figcaption>
  </figure>
</template>
