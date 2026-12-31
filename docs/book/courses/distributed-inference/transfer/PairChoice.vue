<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["首词 12 · 间隔 4","首词 9 · 首间隔 10","首词 9 · 间隔 4"]
const rows=[['分放 1024',9,9,3],['分放 512',10,5,3],['分放 256',12,3,3],['同卡 1024',9,3,2],['分离 1024',9,4,10],['分离 512',10,4,9]]
const ok=computed(()=>rows.map(([,first,old,gap])=>first<=(pick.value?9:12)&&old<=4&&gap<=(pick.value===1?10:4)))
</script>

<template>
  <figure class="di cp ep" data-demo="PairChoice">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">方案 · 首词 · 旧请求最长 · 新请求首间隔</div>
    <div v-for="([name,f,a,g],i) in rows" :key="i" class="cells" style="grid-template-columns:2.3fr 1fr 1fr 1fr">
      <div :class="{on:ok[i]}">{{name}}</div><div :class="{mark:f>(pick?9:12)}">{{f}}</div>
      <div :class="{mark:a>4}">{{a}}</div><div :class="{mark:g>(pick===1?10:4)}">{{g}}</div>
    </div>
    <div class="readout" aria-live="polite">{{ok.filter(Boolean).length}} 个方案达标。{{pick===1?'同卡 1024 和分离 1024。':pick===0?'分放 256 和同卡 1024。':'只有同卡 1024。'}}</div>
    <figcaption>一份新提示，比较表内六行，交接 5 ms。限时单位为毫秒，第二组仅放宽新请求的首间隔，其他间隔仍须不超过 4。</figcaption>
  </figure>
</template>
