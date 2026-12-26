<script setup>
import { computed, ref } from 'vue'
import '../recovery/trace.css'

const size = ref(6)
const busy = ref(false)
const plan = ref(3)
const free = computed(() => size.value - 3 - Number(busy.value))
const alternatives = []
for (let b=1; b<=3; b++) {
  for (let a=1; a<=3; a++) {
    if (a+b>5) continue
    alternatives.push({b,a, pages:Math.ceil(b/2)+Math.ceil((a+1)/2),
      gain:2+[0,7/8,49/32][b-1]+[0,3/4,9/8][a-1]})
  }
}
const best = computed(() => alternatives.filter(x=>x.pages<=free.value).sort((x,y)=>y.gain-x.gain)[0])
const selected = computed(() => alternatives.find(x=>x.b===plan.value && x.a===5-plan.value))
const lanes = computed(() => [
  ['B', ['待输入','提议 1','提议 2'].slice(0,plan.value)],
  ['A', ['旧位置','待输入','提议 1','提议 2'].slice(0,6-plan.value)]
])
</script>

<template>
  <figure class="restore-fig branch">
    <strong>五行验证输入怎样占用新页</strong>
    <div class="opts" role="group" aria-label="分配给 B 和 A 的行数">
      <button v-for="b in [3,2]" :key="b" :aria-pressed="plan===b" @click="plan=b">B {{ b }} 行 · A {{ 5-b }} 行</button>
    </div>
    <div v-for="[name,cells] in lanes" :key="name" class="lane">
      <b>{{ name }}</b>
      <div v-for="i in Math.ceil(cells.length/2)" :key="i" class="sheet">
        <span v-for="j in [0,1]" :key="j"
              :class="cells[2*i-2+j]==='旧位置'?'gold':cells[2*i-2+j]?'blue':''">{{ cells[2*i-2+j] || '空' }}</span>
      </div>
    </div>
    <div class="key">每框一张新页。A 的「旧位置」由原尾页复制，原有三页仍保留。</div>
    <div class="opts" role="group" aria-label="页池总页数">
      总页数
      <button v-for="s in [5,6,7]" :key="s" :aria-pressed="s===size" @click="size=s">{{ s }} 页</button>
    </div>
    <label><input v-model="busy" type="checkbox"> 另有一页尚未读完</label>
    <div class="note" aria-live="polite">
      可用 {{ free }} 页，所选方案需要 {{ selected.pages }} 页。
      <strong>{{ selected.pages>free?'无法同时预留':'可以同时预留' }}</strong>。
      <div v-if="best">最多用五行时，最优分配为 B {{ best.b }} 行、A {{ best.a }} 行，期望交付 {{ best.gain }} 个词元。</div>
      <div v-else>即使各给一行也放不下两条请求。</div>
    </div>
    <figcaption>从六页切到七页，再保留一页给尚未结束的读取。比较右侧新开的页与最优分配。</figcaption>
  </figure>
</template>

<style scoped>
.lane{display:grid;grid-template-columns:1.1rem repeat(2,minmax(0,1fr));gap:.5rem;align-items:center;margin:.45rem 0}
.sheet{display:grid;grid-template-columns:1fr 1fr;gap:.2rem;padding:.22rem;border:1px solid var(--vp-c-text-2);border-radius:.5rem}
.sheet span{background-color:var(--vp-c-bg);padding:.32rem 0;text-align:center;border-radius:.3rem}
.sheet .gold{background:var(--wheat)}
.sheet .blue{background:var(--sky)}
.key{font-size:.84rem;color:var(--vp-c-text-2)}
input{accent-color:var(--sea)}
@media(max-width:480px){.lane{gap:.25rem;font-size:.78rem}.sheet{gap:.08rem;padding:.13rem}}
</style>
