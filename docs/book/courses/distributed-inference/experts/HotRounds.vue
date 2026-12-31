<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["同一轮变慢","分两轮变慢"]
const a=[7,1,1,1]
const b=computed(()=>pick.value?[1,1,1,7]:a)
const sums=computed(()=>a.map((x,i)=>Math.max(x,b.value[i])))
</script>

<template>
  <figure class="di cp ep" data-demo="HotRounds">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">四轮完成用时 · 同一列同时开始</div>
    <div v-for="(r,i) of [a,b,sums]" :key="i">
      {{['秩 0','秩 1','全组等待到'][i]}}
      <div class="cells" style="--n:4">
        <div v-for="(n,j) of r" :key="j" :class="{on:i===2}">
          {{n}}<div class="bar"><i :style="{width:100*n/7+'%'}"></i><i v-if="i!==2" class="extra" :style="{width:100*(sums[j]-n)/7+'%'}"></i></div>
        </div>
      </div>
    </div>
    <div class="readout" aria-live="polite">四轮历时 {{sums.reduce((x,y)=>x+y,0)}} 拍，两卡共空等 {{pick?12:0}} 个设备拍。</div>
    <figcaption>每格满条为七拍。上两行的附加色段表示等待同伴的时间，剩余浅底不计入本轮。</figcaption>
  </figure>
</template>
