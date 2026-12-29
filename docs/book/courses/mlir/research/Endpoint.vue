<script setup>
import {ref,computed} from 'vue'
const x=ref(3), mode=ref(0), t=ref(3)
const u=computed(()=>mode.value===2?2:3)
const y=computed(()=>Math.min(3,Math.max(-2,x.value)))
const replace=computed(()=>mode.value===1?u.value<=t.value:u.value<t.value)
const ok=computed(()=>y.value<t.value)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="分析上界和比较条件的两个错误">
    <b>限幅区间 [−2, 3]</b>
    <div class="bar">
      <button v-for="(item,k) in ['正确','误用 ≤','误报上界 2']" :key="k" :aria-pressed="mode===k" @click="mode=k">{{item}}</button>
    </div>
    <div class="line"><label>输入 x = {{x}}<input type="range" min="-8" max="7" v-model.number="x"></label></div>
    <div class="line"><label>阈值 t = {{t}}<input type="range" min="-8" max="7" v-model.number="t"></label></div>
    <div class="cells" style="--n:6"><span v-for="n in 6" :key="n" :class="{on:n-3===y,edge:n-3>u}">{{n-3}}<small>{{n-3===y?'结果':n-3>u?'漏报':'·'}}</small></span></div>
    <div class="stack">
      <div :class="{edge:y>u}">上界检查　{{y}} ≤ {{u}}　{{y<=u?'成立':'失败'}}</div>
      <div>消除条件　{{u}} {{mode===1?'≤':'&lt;'}} {{t}}　{{replace?'改成真':'保留比较'}}</div>
    </div>
    <div class="result" aria-live="polite">
      比较原值为{{ok?'真':'假'}}，改写后为{{replace||ok?'真':'假'}}。
      <b>{{!ok&&replace?'返回值改变。':y>u?'这次返回值相同，上界仍然错了。':'这个输入没有暴露返回值差异。'}}</b>
    </div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
