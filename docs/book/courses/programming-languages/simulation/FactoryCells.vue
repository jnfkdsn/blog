<script setup>
import { computed, ref } from 'vue'
import cases from '../../../../../examples/programming-languages/semantics/results/factories.json'

const word = ref('fffgf')
const mode = ref('apart')
const step = ref(3)
const alias = computed(() => mode.value === 'alias')
const row = computed(() => cases[word.value][mode.value][step.value])
const names = computed(() => alias.value ? ['f、g'] : ['f', 'g'])
const replies = computed(() => row.value.single[0])
const bad = computed(() => row.value.shared[0].findIndex((v, i) => v !== replies.value[i]))
const caption = computed(() => {
  if (alias.value) return '两个名字共用同一只计数器。更新 f 以后，g 理应读到相同的计数。'
  if (!step.value) return '两次创建后，三版各有 2、4、3 格。只看初值还看不出错误。'
  if (bad.value !== -1) return '第 4 步第一次轮到 g。C 把 f 积下的 3 一起并入 g 的基数，返回了 4。'
  if (step.value === 4) return '第 4 步仍然调用 f。它刚好把增量清零，g 暂时读不到 f 的更新。'
  if (step.value === 5) return '这五个回答都相同。现在 C 中的增量 1 又会同时影响 f 和 g。'
  return '还没有调用过 g。C 的 g 若现在加一，也会读到 f 改过的增量。'
})
</script>

<template>
  <figure class="factory" aria-label="对照三种工厂创建的计数器">
    <div class="choices" role="group" aria-label="如何取得 g">
      <button v-for="(label, key) in { apart: 'g = make 0', alias: 'g = f' }" :key="key"
              type="button" :aria-pressed="mode === key" @click="mode = key">{{ label }}</button>
    </div>
    <div class="choices" role="group" aria-label="调用次序">
      <button v-for="w in Object.keys(cases)" :key="w" type="button"
              :aria-pressed="word === w" @click="word = w">{{ w.split('').join(' ') }}</button>
    </div>
    <div class="control">
      <button type="button" :disabled="!step" @click="step--">上一步</button>
      <b>{{ step ? '第 ' + step + ' 步 · ' + word[step - 1] : '已绑定 f 和 g' }}</b>
      <button type="button" :disabled="step === word.length" @click="step++">下一步</button>
    </div>
    <div aria-live="polite" aria-atomic="true">
      <div class="stores">
        <section v-for="(label, key) in {single:'A · 单格', split:'B · 两格', shared:'C · 外提 d'}" :key="key">
          <strong>{{ label }}</strong>
          <div v-for="(name,i) in names" :key="name" class="line">
            <b>{{ name }}</b>
            <span v-if="key === 'single'">n = {{ row.single[1][i] }}</span>
            <template v-if="key === 'split'">
              <span>b = {{ row.split[1][2*i] }}</span><span>d = {{ row.split[1][2*i+1] }}</span>
            </template>
            <span v-if="key === 'shared'">b = {{ row.shared[1][i+1] }}</span>
          </div>
          <div v-if="key === 'shared'" class="line delta">
            <b>{{ alias ? '唯一的' : '共享的' }}</b><span>d = {{ row.shared[1][0] }}</span>
          </div>
        </section>
      </div>
      <div class="returns">
        <div v-for="(label, key) in { single:'A、B', shared:'C' }" :key="key">
          <span>{{ label }} 返回</span>
          <b v-for="(n, i) in row[key][0]" :key="i" :class="{wrong:n !== replies[i]}">{{ n }}</b>
          <span v-if="!step">—</span>
        </div>
      </div>
      <figcaption>{{ caption }}</figcaption>
    </div>
  </figure>
</template>

<style scoped>
.factory { margin:1.5rem 0; padding:clamp(.6rem,2vw,1rem); border:1px solid var(--vp-c-divider); border-radius:14px; font-size: .91rem; line-height:1.6; }
.choices, .control { display:flex; gap:.4rem; margin-bottom:.45rem; align-items:center; }
.choices button { flex:1; font-family:var(--vp-font-family-mono); font-size:.88rem; }
button { padding:.35rem .65rem; min-height:38px; border:1px solid var(--vp-c-divider); border-radius:7px; }
button[aria-pressed=true] { color:var(--vp-c-brand-1); background:var(--vp-c-brand-soft); border-color:currentColor; font-weight:600; }
button:disabled { opacity:.45; }
button:focus-visible { outline:2px solid var(--vp-c-brand-1); outline-offset:1px; }
.control { justify-content:space-between; margin:.8rem 0; }
.stores { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:.5rem; font-variant-numeric:tabular-nums; }
.stores section { background:var(--vp-c-bg-soft); border-radius:10px; padding:.55rem; }
.stores strong { display:block; margin-bottom:.35rem; }
.line { display:flex; align-items:center; gap:.35rem; margin-top:.3rem; }
.line b { flex:1; }
.line span { background:var(--vp-c-bg); border:1px solid var(--vp-c-divider); border-radius:5px; padding:.12rem .42rem; }
.delta { color:var(--vp-c-brand-1); }
.returns { margin-top:.8rem; padding-top:.55rem; border-top:1px solid var(--vp-c-divider); }
.returns div { display:flex; align-items:center; margin:.15rem 0; }
.returns span:first-child { width:6rem; }
.returns b { text-align:center; width:1.55rem; }
.wrong { color:var(--vp-c-danger-1); outline:1px solid; border-radius:4px; }
.factory figcaption { margin:.55rem 0 0; color:var(--vp-c-text-2); text-align:left; font-size:.9rem; }
@media (max-width: 670px) {
  .stores { grid-template-columns:1fr; }
  .stores section { display:grid; grid-template-columns:4.7rem 1fr; gap:.2rem; align-items:center; }
  .stores strong { grid-row:1 / span 3; margin:0; }
  .line { grid-column:2; margin:0; }
  .line span { padding:.08rem .3rem; }
  .control button { padding-inline:.42rem; }
}
</style>
