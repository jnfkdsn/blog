<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["各自完整","共享专家","分离部署"]
const counts=computed(()=>pick.value===2?[[48,0],[48,0],[0,96],[0,96]]:Array(4).fill([24,48]))
</script>

<template>
  <figure class="di cp ep" data-demo="LayerTrips">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">每台设备 · 注意力行与专家任务分别计数</div>
    <div class="cells" style="--n:2">
      <div v-for="([a,f],i) in counts" :key="i">
        <b>设备 {{i}}</b><br>注意力 {{a}} 行
        <div class="bar"><i :style="{width:a/48*100+'%'}"></i></div>
        专家 {{f}} 项
        <div class="bar"><i class="extra" :style="{width:f/96*100+'%'}"></i></div>
        {{pick===0?8:pick===1?2:i>=2?4:0}} 份权重
      </div>
    </div>
    <div class="readout" aria-live="polite">按均匀路由，平均每位专家 {{pick?24:6}} 行。全组共 {{pick?8:32}} 份专家权重。</div>
    <figcaption>共 96 行，各选两位。上条满格为 48 行，下条为 96 项。图中取未拆微批的一层，均分仅作估计。</figcaption>
  </figure>
</template>
