<script setup>
import { ref, computed } from 'vue'
const r = ref(2), tail = ref(true), stride = ref(2), dilation = ref(1)
const outputs = computed(() => Array.from({length:tail.value ? 4 : 8},
  (_, k) => (tail.value ? 984 : 976) + k))
const inputs = computed(() => {
  const offsets = r.value < 0 ? [0, 1, 2] : [r.value]
  const hits = new Set(outputs.value.flatMap(w =>
    offsets.map(k => w * stride.value + k * dilation.value)))
  const start = Math.min(...hits), end = Math.max(...hits)
  return { hits, start, end, cells: Array.from({length:end - start + 1}, (_, k) => start + k) }
})
</script>

<template>
  <section class="bench" aria-label="卷积的输入坐标与最小连续区间">
    <strong>卷积的输入坐标与最小连续区间</strong>
    <div class="bar">
      <button :aria-pressed="!tail" @click="tail=false">完整块</button>
      <button :aria-pressed="tail" @click="tail=true">尾块</button>
      <button v-for="v in [0,1,2,-1]" :key="v" :aria-pressed="r===v" @click="r=v">{{v===-1?'全部偏移':'r='+v}}</button>
    </div>
    <div class="bar">
      <button v-for="n in [1,2]" :key="'s'+n" :aria-pressed="stride===n" @click="stride=n">步长 {{ n }}</button>
      <button v-for="n in [1,2]" :key="'d'+n" :aria-pressed="dilation===n" @click="dilation=n">膨胀率 {{ n }}</button>
    </div>
    <small>保持 988 个输出。输入宽度为 987 × {{ stride }} + 2 × {{ dilation }} + 1 = {{ 987*stride+2*dilation+1 }}。</small>
    <div class="coords">输出 w　{{ outputs.join('，') }}</div>
    <small>输入坐标按从小到大排列，实线格参与计算，虚线格为间隙。</small>
    <div class="cells">
      <span v-for="x in inputs.cells" :key="x" :class="{hit:inputs.hits.has(x)}">
        {{ x }}<span class="sr">{{ inputs.hits.has(x) ? ' 命中' : ' 间隙' }}</span>
      </span>
    </div>
    <div class="result" aria-live="polite">
      区间 {{ inputs.start }} 至 {{ inputs.end }}，连续 <b>{{ inputs.cells.length }} 格</b>，实际用到 <b>{{ inputs.hits.size }} 格</b>。
      <small>{{ dilation===1 && r>=0 ? '核偏移分块为 1，可对照随书 IR。' : '这是按坐标推算的对照，随书 IR 固定膨胀率为 1，一次只算一个偏移。' }}</small>
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.coords{margin:.65rem 0;font-variant-numeric:tabular-nums}
.cells{display:grid;grid-template-columns:repeat(auto-fit,minmax(3.28rem,1fr));gap:.32rem;margin-top:.55rem}
.cells>span{font-variant-numeric:tabular-nums;font-size:.88rem;text-align:center;padding:.35rem 0;border-radius:5px;border:1px dashed var(--vp-c-text-3);color:var(--vp-c-text-2)}
.cells .hit{font-weight:600;color:var(--tone);background:var(--vp-c-brand-soft);border:1px solid var(--tone)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
@media(max-width:480px){
  .bench .bar{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.3rem}
  .bar:first-of-type button:nth-child(-n+2){grid-column:span 2}
  .bar button{justify-content:center;padding:.2rem 0;font-size:.8rem}
  .cells{grid-template-columns:repeat(auto-fit,minmax(2.32rem,1fr));gap:.19rem}
  .cells>span{font-size:.77rem}
}
</style>
