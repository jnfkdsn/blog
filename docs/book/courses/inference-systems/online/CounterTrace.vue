<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
import data from '../../../../../examples/inference-systems/results/online/tenants.json'
const mode = ref('busy'), step = ref(5)
const events = computed(()=>data[mode.value])
const state = computed(()=>events.value[step.value])
function switchMode(k) {
  mode.value = k
  step.value = k==='busy' ? 5 : events.value.findIndex(e=>e.event.includes('入队'))
}
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(label,k) in {busy:'持续积压',back:'回归时抬升',noLift:'回归时不抬升'}"
          :key="k" :aria-pressed="mode===k" @click="switchMode(k)">{{label}}</button>
      </div>
      <div class="line">
        <button :disabled="step===0" @click="step--">上一步</button>
        <strong>{{state.event}}</strong>
        <button :disabled="step===events.length-1" @click="step++">下一步</button>
      </div>
      <input aria-label="计费事件" type="range" min="0" :max="events.length-1" v-model.number="step">
      <div aria-live="polite">
        <div v-for="(n,i) in ['A','B']" :key="n" class="counts">
          <div class="line"><b>{{n}} · {{state.waiting.includes(n)?'仍有等待请求':'无等待请求'}}</b>
            <span>虚拟 {{state.c[i]}}　实际 {{state.w[i]}}</span>
          </div>
          <div class="track">
            <span :style="{width:state.w[i]/.72+'%'}"></span>
            <i :style="{width:(state.c[i]-state.w[i])/.72+'%'}"></i>
          </div>
        </div>
        <div class="line">本次运行批次 <output>{{state.batch.join('、')||'空'}}</output></div>
      </div>
    </div>
    <figcaption>实色为累计服务，斜纹为抬升。B2 表示这条 B 请求已解码两项。解码事件画在已计费、尚未移除完成者的瞬间。两个槽都被占用时，下一步可以直接解码。</figcaption>
  </figure>
</template>
<style scoped>
.counts{margin:12px 0}
.track{display:flex;background:var(--vp-c-divider);height:14px;border-radius:4px;overflow:hidden}
.track span{background:var(--vp-c-brand-1)}
.track i{background:repeating-linear-gradient(120deg,transparent 0 3px,var(--vp-c-brand-2) 3px 5px)}
button:disabled{opacity:.45}
</style>
