<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["4 行 6 列","6 行 4 列"]
const w=computed(()=>pick.value?4:6)
</script>

<template>
  <figure class="di cp ep" data-demo="GridError">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">第一幅图 · 格内为对象行号</div>
    <div class="matrix" :style="{gridTemplateColumns:'repeat('+w+',1fr)'}">
      <span v-for="j in 24" :key="j" :class="{'blue':j===5,'orange':j===24}">{{j-1}}</span>
    </div>
    <div class="state">最后一个位置 4、{{4+24/w-1}}、{{4+w-1}}<br>下一标记坐标 10、10、10</div>
    <div class="readout" aria-live="polite">行号 4 的坐标 4、{{4+Math.floor(4/w)}}、{{4+4%w}}。{{pick?'它已换到下一行。':'它还在第一行。'}}</div>
    <figcaption>两种网格的起点都是 4。高宽互换只改变位置解释，特征值与序列下标都不变。</figcaption>
  </figure>
</template>
