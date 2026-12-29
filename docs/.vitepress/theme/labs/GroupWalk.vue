<script setup>
import { computed, ref } from 'vue'
import trace from '../../../../examples/mlir/workshop/arrays/groups.json'

const n = ref(11)
const step = ref(2)
const row = computed(() => trace.rows[n.value])
const groups = computed(() => row.value.groups)
const visits = computed(() => groups.value.filter(([, size]) => size === 4).length)
const active = computed(() => groups.value[step.value])
const before = computed(() => Math.max(trace.seed, ...trace.values.slice(0, active.value[0])))
const segment = computed(() => trace.values.slice(active.value[0], active.value[0] + active.value[1]))
function choose(size) {
  n.value = size
  step.value = Math.max(0, Math.min(visits.value, groups.value.length - 1))
}
</script>

<template>
  <figure class="group-walk">
    <div class="size">
      <label>长度 n = {{ n }}
        <input type="range" min="0" max="12" :value="n" aria-label="输入元素个数"
          @input="choose(Number($event.target.value))">
      </label>
      <div class="presets" role="group" aria-label="常用长度">
        <button v-for="k in [0, 3, 4, 5, 11, 12]" :key="k" type="button"
          :aria-pressed="n === k" @click="choose(k)">{{ k }}</button>
      </div>
    </div>
    <div class="counts">
      <div>主循环 <b>{{ visits }}</b> 次</div>
      <div>尾循环 <b>{{ groups.length - visits }}</b> 次</div>
      <div>返回 <b>{{ row.result }}</b></div>
    </div>
    <div class="grid" role="group" aria-label="每一个框对应一次实际执行的循环体">
      <button v-for="([start, size], i) in groups" :key="start" type="button"
        :style="{ gridColumn: 'span ' + size, gridTemplateColumns: 'repeat(' + size + ', 1fr)' }" :aria-pressed="step === i"
        :class="{ tail: size === 1 }" @click="step = i">
        <small>{{ start }}/{{ size }}</small>
        <span v-for="j in size" :key="j">{{ trace.values[start+j-1] }}</span>
      </button>
      <div v-for="j in (12-n)" :key="'unused'+j" class="unused">
        <small>位置 {{ n+j-1 }}</small><span>—</span>
      </div>
    </div>
    <div class="explain" aria-live="polite">
      <template v-if="active">
        <b>{{ active[1] === 4 ? '主循环' : '尾循环' }} · 从位置 {{ active[0] }} 开始</b>
        <div>进入时为 {{ before }}，本次处理 {{ segment.join('，') }}。更新后为 {{ Math.max(before, ...segment) }}。</div>
      </template>
      <template v-else>两个循环都没有进入。直接返回初值 {{ trace.seed }}。</template>
    </div>
    <figcaption>选择一个框查看这次归约。框内上方是实际记录的起点和步长。下方的输入及归约过程由原数组和记录推算。横线表示窗口之外。</figcaption>
  </figure>
</template>

<style scoped>
.group-walk { margin: 22px 0; padding: 16px; font-size: 14px; border-radius: 14px; color: var(--vp-c-text-1); background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider); line-height: 1.6; }
.size, label, .presets, .counts { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.size { justify-content: space-between; }
label { flex: 1 1 215px; font-weight: bold; }
input { min-width: 90px; width: 55%; flex: auto; accent-color: var(--vp-c-brand-1); }
.presets button { padding: 4px; min-width: 32px; }
button, .unused { border-radius: 8px; background: var(--vp-c-bg); color: var(--vp-c-text-1); border: 1px solid var(--vp-c-divider); }
button:focus-visible { outline: 2px solid var(--vp-c-text-1); outline-offset: 2px; }
.counts { justify-content: space-between; margin: 15px 0 10px; }
.counts b { font-size: 18px; color: var(--vp-c-brand-1); }
.grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
.grid button, .unused { display: grid; text-align: center; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); grid-template-rows: auto auto; padding: 5px 0; }
.grid button { background: var(--vp-c-brand-soft); }
.grid button.tail { background: var(--vp-c-warning-soft); }
.grid small { grid-column: 1 / -1; grid-row: 1; font-size: 12px; }
.grid span { grid-row: 2; font: 600 16px/1.55 var(--vp-font-family-mono); }
.unused, figcaption { color: var(--vp-c-text-2); }
.group-walk button[aria-pressed=true] { color: white; background: var(--vp-c-brand-3); }
.explain { margin: 10px 0; background: var(--vp-c-bg); border-radius: 8px; padding: 10px; }
figcaption { font-size: 13px; }
@media (max-width: 450px) {
  .group-walk { padding: 12px; }
  .presets { width: 100%; justify-content: space-between; gap: 3px; }
  .counts { font-size: 13px; gap: 4px; }
  .grid small { font-size: 11px; }
}
</style>
