<script setup>
import { computed, ref } from 'vue'

const props = defineProps({ ssa: Boolean })
const condition = ref(true)
const variant = ref(0)
const labels = props.ssa ? ['φ 写在块首', '参数随跳转传递'] : ['两侧继续', '真侧返回', '两侧返回']
const args = computed(() => props.ssa && variant.value === 1)
const early = computed(() => !props.ssa && variant.value !== 0)
const both = computed(() => !props.ssa && variant.value === 2)
const reaches = computed(() => !both.value && (!early.value || !condition.value))
const path = computed(() => 'A → ' + (condition.value ? 'T' : 'F') + (reaches.value ? ' → J' : ''))
const result = computed(() => early.value || !condition.value ? 10 : 11)
const log = computed(() => early.value && !condition.value ? '调用 outside(10)' : '没有外部调用')
const answer = computed(() => {
  if (props.ssa) return (condition.value ? '从 T 带来 x₁ = 11' : '从 F 带来 x₀ = 10')
  if (early.value) return log.value
  return condition.value ? 'x 从 10 改成 11' : 'x 保持 10'
})
</script>

<template>
  <figure class="flow">
    <div class="opts" role="group" aria-label="输入条件">
      <span>输入 x = 10</span>
      <button v-for="v in [true, false]" :key="String(v)" type="button"
              :aria-pressed="condition === v" @click="condition = v">c 为{{ v ? '真' : '假' }}</button>
    </div>
    <div class="opts" role="group" :aria-label="ssa ? '合流写法' : '控制结构'">
      <button v-for="(label, i) in labels" :key="label" type="button"
              :aria-pressed="variant === i" @click="variant = i">{{ label }}</button>
    </div>
    <div :class="{ paired: ssa }">
    <div>
    <div v-if="ssa" class="legend">控制流 · 经过哪些块</div>
    <svg viewBox="0 0 370 292" role="img" :aria-label="labels[variant] + '，走过 ' + path + '。' + answer + '，返回 ' + result">
      <g class="on">
        <rect x="102" y="9" width="166" height="42" rx="9" />
        <text x="185" y="36">A　判断 c</text>
      </g>
      <g v-for="(left, i) in [true,false]" :key="i" :class="{ on: left === condition }">
        <path :d="left ? 'M145 51 V64 H91 V100' : 'M225 51 V64 H279 V100'" />
        <path :d="left ? 'M85 93 l6 8 6 -8' : 'M273 93 l6 8 6 -8'" />
        <text :x="left ? 69 : 301" y="89">{{ left ? '真' : '假' }}</text>
        <rect :x="left ? 5 : 193" y="104" width="172" height="65" rx="9" />
        <text :x="left ? 91 : 279" y="129" class="bold">{{ left ? 'T' : 'F' }}</text>
        <text :x="left ? 91 : 279" y="154">
          {{ left ? (ssa ? 'x₁ = x₀ + 1' : early ? '返回 x' : 'x ← x + 1')
                  : (both ? '返回 outside(x)' : '直接去 J') }}
        </text>
        <template v-if="left ? !early : !both">
          <path :d="left ? 'M91 169 V223 m-6 -7 l6 8 6 -8' : 'M279 169 V223 m-6 -7 l6 8 6 -8'" />
          <text v-if="args" :x="left ? 52 : 318" y="199">{{ left ? 'J(x₁)' : 'J(x₀)' }}</text>
        </template>
      </g>
      <g v-if="!both" :class="{ on: reaches }">
        <rect x="44" y="227" width="282" height="57" rx="9" />
        <text v-if="ssa" x="185" y="250">{{ args ? 'J(x₂)' : 'J　x₂ = φ [x₁, T] [x₀, F]' }}</text>
        <text x="185" :y="ssa ? 274 : 262">{{ ssa ? '返回 x₂' : early ? 'J　返回 outside(x)' : 'J　返回 x' }}</text>
      </g>
      <text v-else x="185" y="226">两条路都已结束</text>
    </svg>
    </div>
    <div v-if="ssa">
      <div class="legend">值的依赖 · 谁用到了谁</div>
      <svg viewBox="0 0 370 292" role="img"
           :aria-label="(condition ? 'x₀ 经加法产生 x₁，再传给 x₂' : 'x₀ 直接传给 x₂') + '，返回 ' + result">
        <g class="on">
          <rect x="102" y="9" width="166" height="42" rx="9" />
          <text x="185" y="36">输入 x₀ = 10</text>
        </g>
        <g :class="{ on: condition }">
          <path d="M145 51 V64 H90 V95 m-6 -7 6 8 6 -8"/>
          <rect x="6" y="99" width="168" height="42" rx="9"/>
          <text x="90" y="126">x₁ = x₀ + 1</text>
          <path d="M90 141 V185 m-6 -7 6 8 6 -8"/>
          <text x="132" y="171">经 T</text>
        </g>
        <g :class="{ on: !condition }">
          <path d="M225 51 V64 H280 V185 m-6 -7 6 8 6 -8"/>
          <text x="238" y="171">经 F</text>
        </g>
        <g class="on">
          <rect x="54" y="189" width="262" height="43" rx="9"/>
          <text x="185" y="217">{{ args ? '块参数' : 'φ' }}　x₂ = {{ result }}</text>
          <path d="M185 232 V259 m-6 -7 6 8 6 -8"/>
          <text x="185" y="284">返回 x₂</text>
        </g>
      </svg>
    </div>
    </div>
    <figcaption aria-live="polite">
      <strong>{{ path }}</strong>　{{ answer }}，返回 {{ result }}。
    </figcaption>
  </figure>
</template>

<style scoped>
.flow {
  margin: 1.5rem auto;
  padding: 14px 10px 12px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  border-radius: 14px;
  --active: #06665d;
  --tint: #def5ed;
}
:global(.dark .flow) { --active: #72dfc5; --tint: #123c38; }
.opts { display:flex; flex-wrap:wrap; justify-content:center; align-items:center; gap: 5px; margin-bottom: 8px; font-size: 14px; }
.opts span { padding: 0 7px; }
button { padding: 4px 9px; border-radius: 6px; border: 1px solid var(--vp-c-divider); background:var(--vp-c-bg); }
button[aria-pressed=true] { color:var(--active); background:var(--tint); font-weight:600; border-color:currentColor; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset:2px; }
svg { display:block; width:100%; max-width:405px; margin:auto; color:var(--vp-c-text-2); }
.paired { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(256px,100%),1fr)); gap:12px; }
.paired svg { max-width:360px; }
.legend { font-size:14px; text-align:center; font-weight:600; }
.paired text { font-size:19px; }
text { fill:currentColor; text-anchor:middle; font-family:var(--vp-font-family-base); font-size:17px; }
rect, path { stroke:currentColor; stroke-width:1.3; }
rect { fill:var(--vp-c-bg); }
path { fill:none; stroke-linejoin:round; stroke-linecap:round; }
.on, strong { color:var(--active); }
.on rect { fill:var(--tint); stroke-width:2; }
.on path { stroke-width:3; }
.on text, .bold { font-weight: 600; }
figcaption { font-size:15px; text-align:center; margin-top:7px; }
@media (max-width:400px) {
  .opts { font-size:13px; gap: 4px; }
  button { padding:4px 5px; }
  .flow { padding-inline:5px; }
}
</style>
