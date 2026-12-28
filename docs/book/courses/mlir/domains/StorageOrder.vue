<script setup>
import {ref,computed} from 'vue'
const column=ref(false), k=ref(0)
const x=[3,5,7,11,13], init=[1,7,-2]
const nonzero=[[0,0,2],[0,3,-1],[2,1,4]]
const groups=computed(()=>Array.from({length:column.value?5:3},(_,n)=>nonzero.filter(t=>t[Number(column.value)]===n)))
const items=computed(()=>groups.value[k.value])
const y=computed(()=>{
  const out=[...init]
  groups.value.slice(0,k.value+1).flat().forEach(([i,j,a])=>out[i]+=a*x[j])
  return out
})
function setMode(t){column.value=t;k.value=0}
</script>

<template>
  <section class="bench device-plot domain" aria-label="行压缩和列压缩的累加顺序">
    <strong>一次完成一段，观察结果缓冲区</strong>
    <div class="bar"><button :aria-pressed="!column" @click="setMode(false)">CSR 按行</button><button :aria-pressed="column" @click="setMode(true)">CSC 按列</button></div>
    <div class="cells" :style="{'--n':groups.length}"><button v-for="(_,n) in groups" :key="n" :aria-pressed="n===k" @click="k=n">{{column?'列':'行'}} {{n}}</button></div>
    <div class="cells" style="--n:5"><span v-for="n in 15" :key="n" :class="{on:items.some(([i,j])=>i*5+j===n-1),empty:!nonzero.some(([i,j])=>i*5+j===n-1)}">{{nonzero.find(([i,j])=>i*5+j===n-1)?.[2]??'·'}}</span></div>
    <small>初值 [1, 7, −2]。下面是从头算完第 {{k}} {{column?'列':'行'}}后的值。</small>
    <div class="cells"><span v-for="(v,n) in y" :key="n" :class="{on:column?items.some(([i])=>i===n):n===k}"><small>y[{{n}}]</small>{{v}}</span></div>
    <div class="result" aria-live="polite">
      <div v-for="[i,j,a] in items" :key="j*3+i">向 y[{{i}}] 累加 {{a}} × {{x[j]}}</div>
      <span v-if="!items.length">{{column?'空列，本轮不写结果。':'空行，写回初值 7。'}}</span>
      <small>{{column?'第 0、3 列先后写到 y[0]。':'每一行在内层归约结束后写回一次。'}}</small>
    </div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
