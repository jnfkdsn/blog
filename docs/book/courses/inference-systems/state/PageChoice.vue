<script setup>
import { ref, computed } from 'vue'
const u = ref(-1)
const far = ref(false)
const b = computed(() => far.value ? 8 : 4)
const result = computed(() => {
  const a1 = 6, a2 = -6 * u.value, b1 = b.value * (1-u.value)
  const cap = a1 + Math.max(0,a2), pick = cap >= b1
  const za = Math.exp(a1/Math.SQRT2) + Math.exp(a2/Math.SQRT2)
  const zb = 2*Math.exp(b1/Math.SQRT2)
  return {pick, items:[
    ['A',a1,a2,cap,za/(za+zb)],
    ['B',b1,b1,b1,zb/(za+zb)]
  ]}
})
</script>
<template>
  <figure class="pages">
    <figcaption>坐标上界选出的页，实际有多少注意力？</figcaption>
    <label>查询向量 (1, {{ u.toFixed(1) }})
      <input type="range" v-model.number="u" min="-1" max="1" step="0.1">
    </label>
    <label><input type="checkbox" v-model="far"> 把 B 的两个键都换成 (8, −8)</label>
    <div class="grid" aria-live="polite">
      <div v-for="([name, s1, s2, cap, p],i) in result.items" :key="name"
        :class="{picked: i===Number(!result.pick)}">
        <strong>{{ name }} 页 {{ i===Number(!result.pick) ? '· 入选' : '' }}</strong>
        <div>{{ i ? '(' + b + ', −' + b + ')  × 2' : '(6, 0)　(0, −6)' }}</div>
        <div>点积 {{ s1.toFixed(1) }}，{{ s2.toFixed(1) }}</div>
        <div>上界 {{ cap.toFixed(1) }}</div>
        <div class="rail" aria-hidden="true"><span :style="{width:p*100+'%'}"/></div>
        概率之和 {{ (p*100).toFixed(2) }}%
      </div>
    </div>
    <small>只选一页，上界相同则选 A。下方的概率由四个真实点积除以 √2 后共同做 softmax 得到。</small>
  </figure>
</template>
<style scoped>
.pages{margin:1.4rem 0;padding:15px;background:var(--vp-c-bg-soft);border-radius:12px;border:1px solid var(--vp-c-divider);font-size:.91rem;line-height:1.75;font-variant-numeric:tabular-nums}
figcaption{font-weight:650}
label{display:block;margin:7px 0}
input{accent-color:#248d80;vertical-align:middle}
input[type=range]{display:block;width:100%;margin:9px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(168px,100%),1fr));gap:8px;margin:12px 0}
.grid>div{padding:10px 12px;background:var(--vp-c-bg);border:2px solid var(--vp-c-divider);border-radius:8px}
.grid>div.picked{border-color:#238d79}
.rail{background:var(--vp-c-divider);height:9px;border-radius:5px;overflow:hidden;margin-top:6px}
.rail span{display:block;background:#9c87d9;height:100%}
.picked span{background:#279c89}
small{display:block;font-size:.82rem;color:var(--vp-c-text-2)}
</style>
