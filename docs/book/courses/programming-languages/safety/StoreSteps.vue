<script setup>
import { computed, ref } from 'vue'
import record from '../../../../../examples/programming-languages/semantics/results/types.json'

const rows = record.heap
const step = ref(0)
const row = computed(() => rows[step.value])
const actions = {start:'初态', alloc:'分配', 'β':'代入实参', write:'写入', seq:'顺序', read:'读取'}
function delta(i) {
  const before = rows[step.value - 1]?.cells[i]
  if (!before) return '新分配'
  return before[1] !== row.value.cells[i][1] ? '原为 ' + before[1] : ''
}
</script>

<template>
  <figure class="store-run">
    <div class="toolbar">
      <button :disabled="!step" @click="step--">上一步</button>
      <span>{{ step }} / {{ rows.length-1 }}</span>
      <button :disabled="step===rows.length-1" @click="step++">下一步</button>
      <button @click="step=0">重置</button>
    </div>
    <div aria-live="polite">
      <div class="expression">
        <span>{{ actions[row.rule] }}　表达式类型 {{ row.result }}</span>
        <div>{{ row.term }}</div>
      </div>
      <div class="entry header"><div>位置</div><div>内容 σ</div><div>内容类型 Σ</div></div>
      <div class="cells">
        <div v-if="!row.cells.length" class="empty">两张表都为空</div>
        <div v-for="([loc,v,t],i) in row.cells" :key="loc" class="entry" :class="{changed:delta(i)}">
          <b>{{ loc }}</b><div>{{ v }} <small>{{ delta(i) }}</small></div><div>{{ t }}</div>
        </div>
      </div>
    </div>
    <figcaption>每前进一步，显示归约后的表达式和实际存储。把第 4 步与第 5 步来回切换，比较 ℓ₁ 的内容和内容类型。</figcaption>
  </figure>
</template>

<style scoped>
.store-run{border:1px solid var(--vp-c-divider);padding:16px;margin:24px 0;border-radius:12px;font-size:15px}
.toolbar{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
button{background:var(--vp-c-bg-soft);padding:5px 12px;border-radius:6px}
button:nth-of-type(2){color:var(--vp-button-brand-text);background:var(--vp-button-brand-bg)}
button:disabled{opacity:.5;cursor:default}
.expression{margin:16px 0 12px;padding:12px;background:var(--vp-c-bg-soft);border-radius:6px}
.expression div{font:15px/1.55 var(--vp-font-family-mono);min-height:3.1em;overflow-wrap:anywhere}
.entry{display:grid;grid-template-columns:1fr 2fr 1.6fr;padding:7px 10px;align-items:center;border-bottom:1px solid var(--vp-c-divider);line-height:26px}
.cells{min-height:123px}
.header,figcaption,.empty,.expression span{font-size:13px;color:var(--vp-c-text-2)}
.empty{text-align:center;padding-top:15px}
.changed{background:var(--vp-c-brand-soft)}
small,.entry b{color:var(--vp-c-brand-1)}
figcaption{margin-top:12px;line-height:1.65}
@media(max-width:540px){.store-run{padding:9px;font-size:14px}.toolbar{gap:6px}button{padding:5px 8px}.expression div{font-size:14px;min-height:4.65em}.entry{padding:7px 4px}}
</style>
