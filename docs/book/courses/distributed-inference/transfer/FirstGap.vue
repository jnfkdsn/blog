<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["立即交付","等交接再发","免传输"]
const r=computed(()=>pick.value===2?9:14)
const t=computed(()=>Math.ceil(r.value/3)*3)
const u=computed(()=>pick.value===1?r.value:9)
const stages=computed(()=>[['预填充',0,9],['交接',9,r.value],['等 D',r.value,t.value],['解码',t.value,t.value+4]])
</script>

<template>
  <figure class="di cp ep" data-demo="FirstGap">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">时间范围 0–19 ms</div>
    <template v-for="[name,a,b] in stages" :key="name">
      <div>{{name}} · {{a===b?'无需等待':a+' 至 '+b}}</div>
      <div class="ruler"><i v-if="b>a" :class="{alt:a>=9}" :style="{left:a/19*100+'%',width:(b-a)/19*100+'%'}"></i></div>
    </template>
    <div class="cells" style="--n:2"><div>首项<br><b>{{u}} ms</b></div><div>第二项<br><b>{{t+4}} ms</b></div></div>
    <div class="readout" aria-live="polite">第一次间隔 {{t+4-u}} ms。{{pick===1?'前端保留首项 5 ms。':pick===2?'正好赶上时刻 9。':'D 要等到时刻 15。'}}</div>
    <figcaption>三种选择都在时刻 9 选出首项。这里忽略客户端通信和输出合并。</figcaption>
  </figure>
</template>
