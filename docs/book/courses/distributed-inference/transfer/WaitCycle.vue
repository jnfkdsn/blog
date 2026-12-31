<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["各持两页","先满足 A","留一页机动"]
const owned=computed(()=>[[2,2],[3,1],[2,1]][pick.value])
const free=computed(()=>4-owned.value[0]-owned.value[1])
</script>

<template>
  <figure class="di cp ep" data-demo="WaitCycle">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">总容量 4 · A、B 各需 3 页</div>
    <div class="cells" style="--n:4">
      <div v-for="j in 4" :key="j" :class="j<=owned[0]?'on':j<=4-free?'mark':''">{{j<=owned[0]?'A':j<=4-free?'B':'空'}}</div>
    </div>
    <div class="pair"><div v-for="(h,i) in owned" :key="i">{{i?'B':'A'}} 缺 {{3-h}} 页<br>{{3-h<=free?'可完成':'等待'}}</div></div>
    <div class="readout" aria-live="polite">空闲 {{free}} 页。{{['都缺 1 页，双方都要等对方。','A 能完成，随后可释放 3 页。','可以给 A，完成后再安排 B。'][pick]}}</div>
    <figcaption>假设无额外空间，必须集齐三页才能完成并释放。第三种选择中两条请求只占三页。</figcaption>
  </figure>
</template>
