<script setup>
import { ref, computed } from 'vue'
const width = ref(16)
const column = ref(16)
const q = computed(() => Math.floor(column.value / width.value))
const groups = computed(() => Array.from({length: Math.ceil(17 / width.value)}, (_, g) =>
  Array.from({length: width.value}, (_, u) => g * width.value + u)))
</script>

<template>
  <figure class="column-tiles">
    <div class="widths" role="group" aria-label="每组宽度">
      <span>组宽 B</span>
      <button type="button" v-for="n in [4, 8, 16]" :key="n" :aria-pressed="n === width" @click="width = n">{{ n }}</button>
    </div>
    <label>列号 j = {{ column }}
      <input v-model.number="column" type="range" min="0" max="16" step="1">
    </label>
    <div class="grid" :style="{ '--count':width }" aria-hidden="true">
      <div class="line top"><span>u</span><span v-for="u in width" :key="u">{{ u-1 }}</span></div>
      <div v-for="(group,g) in groups" :key="g" class="line">
        <span :class="{active:q===g}">q={{g}}</span>
        <span v-for="j in group" :key="j" class="cell" :class="{off:j>=17,here:j===column}">{{j<17 ? j : '×'}}</span>
      </div>
    </div>
    <figcaption aria-live="polite">
      <strong>{{column}} = {{q}} × {{width}} + {{column % width}}</strong>
      <div>第 {{q}} 组，组内位置 {{column%width}}。共 {{groups.length}} 组，末组有效 {{17-(groups.length-1)*width}} 列。</div>
      <div class="legend">格中是列号，× 表示不执行计算。</div>
    </figcaption>
  </figure>
</template>

<style scoped>
.column-tiles{margin:24px 0;padding:18px;background:var(--vp-c-bg-soft);border-radius:14px;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.65;--accent:#096657;--fill:#cff3e7}
:global(.dark .column-tiles){--accent:#86ead1;--fill:#11453c}
.widths,label{display:flex;gap:9px;align-items:center}
button{min-height:36px;padding:3px 15px;border:1px solid var(--vp-c-divider);border-radius:8px;background:var(--vp-c-bg)}
label{margin:13px 0}
input{accent-color:var(--accent);flex:1;min-width:60px;cursor:pointer}
button[aria-pressed=true],.here{color:var(--accent);border-color:currentColor;font-weight:650;background:var(--fill)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.line{display:grid;grid-template-columns:36px repeat(var(--count),minmax(0,1fr));text-align:center;align-items:center;gap:3px;margin-top:4px}
.cell{background:var(--vp-c-bg);padding:5px 0;border-radius:5px}
.cell.here{background:var(--fill);box-shadow:inset 0 0 0 2px var(--accent)}
.off{background:transparent;color:var(--vp-c-text-2);border:1px dashed var(--vp-c-divider);padding:4px 0}
.top,.legend{font-size:13px;color:var(--vp-c-text-2)}
.active,strong{color:var(--accent);font-weight:650}
figcaption{margin-top:14px}
strong{font-size:17px}
@media(max-width:550px){.column-tiles{padding:10px}.line{grid-template-columns:26px repeat(var(--count),minmax(0,1fr));gap:1px;font-size:clamp(10px,2.9vw,13px)}.cell{border-radius:3px}.cell.here{box-shadow:inset 0 0 0 1px var(--accent)}}
</style>
