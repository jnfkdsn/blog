<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["按层放置","交换层 0 和 1"]
const rows=computed(()=>pick.value?[[3538,.266873],[702,.210565],[1378,.47029]]:[[3538,.000001613],[702,.000001809],[264,.000001495]])
</script>

<template>
  <figure class="di cp ep" data-demo="KVCheck">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="cells" style="--n:2">
      <div v-for="i in [0,1]" :key="i" :class="pick?'mark':'on'">源层 {{i}} → 目标层 {{pick?1-i:i}}</div>
    </div>
    <div class="note">每次预测 · 实际最高分编号与总变差</div>
    <div v-for="([id,tv],i) in rows" :key="i">
      输入 {{[576,3538,702][i]}} → <b :class="{hot:id!==[3538,702,264][i]}">{{id}}</b> · {{tv.toPrecision(3)}}
      <div class="bar"><i :style="{width:tv*200+'%'}"></i></div>
    </div>
    <div class="readout" aria-live="polite">DONE · {{pick?2:0}} 层不匹配。{{pick?'前两次首选仍与独算相同。':'三次都与独算接近。'}}</div>
    <figcaption>固定三次输入。满格为总变差 0.5，正常分支的条短到几乎不可见。</figcaption>
  </figure>
</template>
