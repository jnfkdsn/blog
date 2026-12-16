<script setup>
import { ref, computed } from 'vue'
import results from '../../../../../examples/mlir/ir-construction/results/paths.json'
const input = ref(10)
const cond = ref(true)
const changed = ref(false)
const row = computed(() => results.find(r => r.x === input.value && r.cond === cond.value))
const left = computed(() => row.value.choose_increment)
const right = computed(() => changed.value ? row.value.adjust : row.value.choose_scf)
const from = computed(() => cond.value ? '%inc' : '%x')
const yielded = computed(() => !cond.value && changed.value ? '%dec' : from.value)
</script>

<template>
  <figure class="choice-trace" aria-label="同一输入下显式分支和结构化选择的结果">
    <div class="switches">
      <div role="group" aria-label="选择输入">
        <span>x</span>
        <button type="button" v-for="n in [10,0,-3]" :key="n" :aria-pressed="input===n" @click="input=n">{{ n }}</button>
      </div>
      <div role="group" aria-label="选择条件">
        <span>条件</span>
        <button type="button" v-for="flag in [true,false]" :key="String(flag)" :aria-pressed="cond===flag" @click="cond=flag">{{ flag ? '真' : '假' }}</button>
      </div>
    </div>
    <div class="paths" aria-live="polite">
      <div class="route">
        <b>CF · {{ cond ? '^left' : '^right' }}</b>
        <div>{{ cond ? '%inc = '+left : '沿用 %x' }}</div>
        <div>传 {{ from }} 给 ^join</div>
        <div class="destination">块参数 <strong>{{ left }}</strong></div>
      </div>
      <div class="route" :class="{diff:right!==left}">
        <b>SCF · {{ cond ? 'then' : 'else' }}</b>
        <div>{{ cond ? '%inc = '+right : changed ? '%dec = '+right : '沿用 %x' }}</div>
        <div>yield {{ yielded }}</div>
        <div class="destination">选择结果 <strong>{{ right }}</strong></div>
      </div>
    </div>
    <label><input type="checkbox" v-model="changed" /> 只把 SCF 的假侧改成 x − 1</label>
    <figcaption aria-live="polite">
      <template v-if="!changed">两边都返回 {{ left }}。{{ cond ? '加法的结果离开真侧。' : '没有执行加法，直接交回输入。' }}</template>
      <template v-else-if="cond">两边都返回 {{ left }}。改动只在假侧，这一次没有走到它。</template>
      <template v-else>返回值相差 1。SCF 版本多执行了一次减法，交出的是 %dec。</template>
    </figcaption>
  </figure>
</template>

<style scoped>
.choice-trace{border:1px solid var(--vp-c-divider);border-radius:14px;padding:16px;margin:1.4rem 0;font-size:15px}
.switches,.switches div,.choice-trace label{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.switches{justify-content:space-between;gap:9px}
.switches span{margin-right:4px;font-weight:600}
.switches button{min-width:39px;padding:5px 9px;border-radius:7px;border:1px solid var(--vp-c-divider);background:var(--vp-c-bg-soft);cursor:pointer}
.switches button:focus-visible,.switches button:hover{outline:2px solid var(--vp-c-brand-1);outline-offset:1px}
.switches button[aria-pressed=true]{color:#fff;background:#4545ba;border-color:transparent}
.paths{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,170px),1fr));gap:12px;margin:16px 0}
.route{padding:12px 14px 9px;background:var(--vp-c-bg-soft);border-radius:10px;line-height:1.8;font-family:var(--vp-font-family-mono);font-size:14px}
.route b{display:block;margin-bottom:5px;font-size:15px}
.destination{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--vp-c-divider);margin-top:9px;padding-top:6px;font-family:var(--vp-font-family-base);color:var(--vp-c-brand-1)}
.diff{background:var(--vp-c-warning-soft)}
.diff .destination{color:var(--vp-c-warning-1)}
.destination strong{font-size:21px}
.choice-trace label{cursor:pointer;min-height:36px;font-size:14px}
.choice-trace input{appearance:auto;width:17px;height:17px;accent-color:var(--vp-c-brand-3);cursor:pointer}
.choice-trace figcaption{margin-top:6px;line-height:1.75;color:var(--vp-c-text-2);font-size:14px}
</style>
