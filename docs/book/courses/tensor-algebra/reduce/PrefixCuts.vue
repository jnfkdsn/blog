<script setup>
import { computed, ref } from 'vue'
import '../unit.css'
const v=[3,5,7,2,4], edges=[0,2,2,5,5]
const sum=[0]
for(const x of v) sum.push(sum.at(-1)+x)
const which=ref(2)
const l=computed(()=>edges[which.value]),r=computed(()=>edges[which.value+1])
</script>
<template>
  <figure class="ta-figure" aria-label="从两个切口读取一段和">
    <div class="ta-label">选一段，找这段两端的累计值</div>
    <div class="ta-bar">
      <button v-for="i in 4" :key="i" :aria-pressed="which===i-1" @click="which=i-1">段 {{ i-1 }}</button>
    </div>
    <div class="ta-label">切口编号与前缀和</div>
    <div class="cuts">
      <div v-for="(x,i) in sum" :key="i" :style="{gridColumn:2*i+1}">
        <small>{{ i }}</small>
        <div class="ta-cell" :class="{'ta-hit':l===i||r===i}">{{ x }}</div>
      </div>
    </div>
    <div class="items">
      <div v-for="(x,i) in v" :key="i" :style="{gridColumn:2*i+2}"
        class="ta-cell" :class="{'ta-alt':l<=i&&i<r}">+{{ x }}</div>
    </div>
    <div class="ta-label">每跨过一个元素，累计值增加相应的量。</div>
    <figcaption class="ta-note" aria-live="polite">
      第 {{ which }} 段{{ l===r?'两端是同一个切口':'从切口 '+l+' 到切口 '+r }}，共有 {{ r-l }} 项。<br>
      P[{{ r }}] − P[{{ l }}] = {{ sum[r] }} − {{ sum[l] }} = {{ sum[r]-sum[l] }}
    </figcaption>
  </figure>
</template>
<style scoped>
.cuts,.items{display:grid;grid-template-columns:repeat(12,1fr);text-align:center;margin:4px 0}
.cuts>div,.items>div{grid-column-end:span 2!important;min-width:0}
.ta-figure .ta-cell{min-width:0;padding:5px 1px;margin:0 2px}
.items>div{font-size:13px}
</style>
