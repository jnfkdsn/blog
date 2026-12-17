<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
const arrival = ref(2)
const continuous = ref(true)
const first = computed(() => Math.max(continuous.value ? 2 : 5, arrival.value))
const end = computed(() => first.value + 3)
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(s,j) in ['固定成员','逐轮补入']" :key="s"
          :aria-pressed="continuous === !!j" @click="continuous=!!j">{{ s }}</button>
      </div>
      <label>C 在第 {{arrival}} 轮中途到达
        <input type="range" v-model.number="arrival" min="1" max="5">
      </label>
      <div class="grid">
        <small v-for="i in 8" :key="i" :class="{at:i===arrival}">{{i}}{{ i===arrival ? '↓' : '' }}</small>
        <span v-for="i in 8" :key="'a'+i" :class="{a:i<=5,void:i>end}">{{i<=5?'A':'·'}}</span>
        <span v-for="i in 8" :key="'b'+i" :class="{b:i<=2,c:i>first && i<=end,void:i>end}">
          {{ i<=2?'B':i>first?'C':'·' }}
        </span>
      </div>
      <div class="note">每列一轮，箭头标到达，点表示空位。第二行沿用 B 的显示位置，C 始终拥有自己的历史。</div>
      <div class="line" aria-live="polite"><span>C 首次输出在时刻 {{first+1}}</span><output>共 {{end}} 轮</output></div>
    </div>
    <figcaption>只比较成员变化。两行共推进十次，轮长固定，页数充足。横轴标的是轮次，时刻 0 开始执行第一轮。</figcaption>
  </figure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:4px;text-align:center}
.grid span{background:var(--vp-c-bg);border-radius:5px;line-height:2.2;font-weight:600}
.grid .a{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1)}
.grid .b{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1)}
.grid .c{background:var(--vp-c-tip-soft);color:var(--vp-c-tip-1);border:1px solid currentColor}
.grid .void{visibility:hidden}
.grid .at{font-weight:700;color:var(--vp-c-brand-1)}
</style>
