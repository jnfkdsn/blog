<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["目标位置优先","目标头优先","误用连续复制"]
const offsets=computed(()=>pick.value===1?[0,1,2,3,4,5,6,7]:[0,4,8,12,16,20,24,28])
</script>

<template>
  <figure class="di cp ep" data-demo="PageStride">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">源端头 0 的八个键 · 位置 0–7</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)"><span v-for="i in 8" :key="i" class="blue">{{i-1}}</span></div>
    <div class="note">目标向量偏移 · 每行 8 个，框出应写地址</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)">
      <span v-for="i in 32" :key="i" :class="{picked:offsets.includes(i-1),blue:pick===2?i===1:offsets.includes(i-1),orange:pick===2&&i<=8&&i>1}">{{i-1}}</span>
    </div>
    <div class="readout" aria-live="polite">{{pick===2?'偏移 1 覆盖了头 1。连续写的八个键只有首项位置正确。':'前两个键落在 0 和 '+offsets[1]+'。'}}</div>
    <figcaption>只追踪头 0 的键。数字以 512 字节为单位，橙色表示写入了错误的内容。</figcaption>
  </figure>
</template>
