<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const mode=ref(0)
const order=computed(()=>mode.value===0?[[0,1],[1,0]]:mode.value===1?[[0,1],[0,1]]:[[1,0],[1,0]])
const keys=['B:7','C:0'], values=[207,300]
const sums=computed(()=>order.value[0].map((v,j)=>values[v]+10*values[order.value[1][j]]))
</script>
<template>
  <figure class="di" data-demo="RowOrder">
<div class="choose"><button v-for="(m,i) in ['各按本地槽','先按请求对齐','共同反序']" :key="m" :aria-pressed="mode===i" @click="mode=i">{{m}}</button></div>
<div class="pair"><div v-for="(s,j) in sums" :key="j">
<b>批内第 {{j}} 行</b>
<div v-for="(row,r) in order" :key="r" :class="{bad:!mode&&r}">秩 {{r}}　{{keys[row[j]]}}<br>{{r?'+ ':''}}{{values[row[j]]*(r?10:1)}}</div>
<b>= {{s}}</b>
</div></div>
<div class="readout" aria-live="polite">{{!mode?'两项都混合了不同请求，无法靠交换结果恢复。':mode===2?'交换两行后得到':'按原顺序得到'}}{{mode?' B:7 = 2277，C:0 = 3300。':''}}总和 {{sums[0]+sums[1]}}。</div>
<figcaption>固定第 1 轮两侧贡献。第一项操作按各自状态槽升序打包，另两项按共同约定打包。</figcaption>
  </figure>
</template>
