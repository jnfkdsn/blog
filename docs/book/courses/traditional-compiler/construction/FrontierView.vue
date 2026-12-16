<script setup>
import { ref, computed } from 'vue'
import MarkGraph from './MarkGraph.vue'
const parent = { A:null, B1:'A', B2:'B1', B3:'B1', B4:'B2', B5:'B2' }
const edges = ['A B1','B1 B2','B1 B3','B2 B4','B2 B5','B5 B1','B4 B3'].map(e => e.split(' '))
const ids = Object.keys(parent)
const d = ref('B2')
function below(b) {
  for (let x=b; x; x=parent[x]) if (x===d.value) return true
  return false
}
const region = computed(() => ids.filter(below))
const examples = computed(() => edges.filter(([p,q])=>below(p) && (!below(q)||q===d.value)))
const frontier = computed(() => [...new Set(examples.value.map(([,q])=>q))].sort())
</script>

<template>
  <figure class="pair" aria-label="沿控制流边寻找支配边界">
    <div class="pick" role="group" aria-label="选择定义所在的块">
      <button v-for="b in ids" :key="b" :aria-pressed="d===b" @click="d=b">{{ b }}</button>
    </div>
    <div class="panes">
      <div><b>支配树 · 着色的是子树</b>
        <MarkGraph tree :focus="d" :region="region" :alt="d+' 支配 '+region.join('、')"/>
      </div>
      <div><b>控制流图 · 虚线框是边界</b>
        <MarkGraph :focus="d" :region="region" :boundary="frontier"
          :witness="examples.map(([p,q])=>p+q)" :alt="'满足条件的边 '+(examples.map(e=>e.join(' 到 ')).join('，') || '无')"/>
      </div>
    </div>
    <figcaption aria-live="polite">
      <strong>DF({{ d }}) = {{ frontier.length ? '{'+frontier.join(', ')+'}' : '∅' }}</strong>
      <div>{{ examples.length ? examples.map(e=>e.join(' → ')).join('，') : '没有符合条件的边。' }}
        {{ d==='B1' ? '回到 B1 也算。B1 支配自己，却不严格支配自己。' : '' }}</div>
    </figcaption>
  </figure>
</template>
<style scoped>
.pair{margin:1em 0;border:1px solid var(--vp-c-divider);border-radius:14px;padding:12px;font-size:14px;line-height:1.7}
.pick{display:flex;justify-content:center;gap:5px;flex-wrap:wrap}
button{min-width:36px;border-radius:8px;background:var(--vp-c-bg-soft);padding:6px}
button[aria-pressed=true]{background:var(--vp-c-brand-1);color:var(--vp-c-bg)}
.panes{display:grid;gap:12px;text-align:center;padding:12px 0}
figcaption{border-top:1px solid var(--vp-c-divider);padding:10px 4px 0}
@media(min-width:600px){.panes{grid-template-columns:1fr 1fr}}
</style>
