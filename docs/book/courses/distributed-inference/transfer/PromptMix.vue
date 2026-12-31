<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["整段 1024","每段 512","每段 256","每段 128"]
const n=computed(()=>2**pick.value)
const dt=computed(()=>1+8/n.value)
</script>

<template>
  <figure class="di cp ep" data-demo="PromptMix">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">N 的提示进度 · 共 1024 行</div>
    <div class="segments"><span v-for="i in n" :key="i" style="flex:1">{{1024/n}}</span></div>
    <div class="note">同步返回点 · 自到达起的毫秒数</div>
    <div class="cells" :style="{'--n':Math.min(n,4)}">
      <div v-for="i in n" :key="i" :class="dt>4?'mark':'on'">
        A{{i}}<br><b>{{i*dt}}</b>
      </div>
    </div>
    <div class="readout" aria-live="polite">A 每次间隔 {{dt}} ms，N 首词在 {{dt*n}} ms。{{dt>4?'A 超过 4 ms 时限。':'A 达标。'}}</div>
    <figcaption>每段结束时 A 收到一项。固定 1 ms 的开销随段数重复，N 要等最后一段。</figcaption>
  </figure>
</template>
