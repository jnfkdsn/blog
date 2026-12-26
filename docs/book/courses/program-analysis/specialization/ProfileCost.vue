<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'

const hits=ref(97), extra=ref(20)
const saving=computed(()=>4*hits.value)
const cost=computed(()=>100+extra.value)
const net=computed(()=>saving.value-cost.value)
</script>
<template>
  <StudyFigure label="100 次调用的收益估计 · 假设成本单位">
    <div class="controls">
      <button :aria-pressed="hits===97" @click="hits=97">训练分布</button>
      <button :aria-pressed="hits===2" @click="hits=2">变化后</button>
      <button :aria-pressed="net===0" @click="hits=cost/4">恰好持平</button>
    </div>
    <label>命中次数 {{ hits }}<input v-model.number="hits" type="range" min="0" max="100" /></label>
    <label>额外固定成本 {{ extra }}<input v-model.number="extra" type="range" min="0" max="200" step="4" /></label>
    <div class="sheet" aria-live="polite">
      <div>命中节省　{{ hits }} × 4 = {{ saving }}</div>
      <div class="track"><i :style="{width:saving/4+'%'}"/></div>
      <div>守卫和固定成本　100 + {{ extra }} = {{cost}}</div>
      <div class="track"><i class="fee" :style="{width:cost/4+'%'}"/></div>
      <b class="value">{{net>0 ? '预计节省 '+net : net<0 ? '预计多花 '+(-net) : '恰好持平'}}</b>
    </div>
    <div class="hint">两条横条使用同一个刻度，满格是 400。这里只有调用次数来自实验。</div>
  </StudyFigure>
</template>
<style scoped>
label{display:block;margin:12px 0}
input{display:block;width:100%;height:26px;accent-color:var(--ink)}
.track{background:var(--vp-c-bg-soft);height:10px;border-radius:8px;overflow:hidden;margin:5px 0 13px}
i{display:block;height:100%;background:var(--ink)}.fee{background:var(--accent)}
</style>
