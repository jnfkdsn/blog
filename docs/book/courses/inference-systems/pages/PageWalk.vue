<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
const selected = ref(2)
const moved = ref(false)
const ids = [6, 2, 7, 1, 3]
const table = computed(() => [3, moved.value ? 4 : 0, 1])
const logical = computed(() => Math.floor(selected.value / 2))
const addr = computed(() => table.value[logical.value] * 2 + selected.value % 2)
function label(slot) {
  if (slot === 4 || slot === 5) return 'C · ' + (slot === 4 ? 9 : 4)
  const j = table.value.indexOf(Math.floor(slot / 2))
  const i = 2 * j + slot % 2
  if (j < 0) return '空闲'
  return i < ids.length ? 'B · ' + ids[i] : '未写入'
}
</script>

<template>
  <figure class="perf">
    <div class="sheet">
      <strong>选择 B 的逻辑位置</strong>
      <div class="opts">
        <button v-for="(_,i) in ids" :key="i" :aria-label="'位置 '+i"
          :aria-pressed="i===selected" @click="selected=i">{{ i }}</button>
      </div>
      <div class="line">
        <span>页表 [<span v-for="(p,i) in table" :key="i">{{ i?', ':'' }}<b :class="{active:i===logical}">{{ p }}</b></span>]</span>
        <button :aria-pressed="moved" @click="moved=!moved">{{ moved ? '移回页 0' : '将页 0 移到页 4' }}</button>
      </div>
      <div class="matrix">
        <span>物理页</span><span>槽 0</span><span>槽 1</span>
        <template v-for="p in [0,1,2,3,4]" :key="p">
          <span>{{ p }}</span>
          <span v-for="s in [0,1]" :key="s" class="slot" :class="{active:addr===2*p+s}">{{ label(2*p+s) }}</span>
        </template>
      </div>
      <output>位置 {{ selected }} → 逻辑页 {{ logical }} → 物理页 {{ table[logical] }}，槽 {{ selected%2 }}。线性槽号 {{ addr }}，对应编号 {{ ids[selected] }}。</output>
    </div>
    <figcaption>每格用请求名和输入编号标记 KV。迁移后，位置 2 和 3 都从新页读取，C 的两个位置不动。</figcaption>
  </figure>
</template>

<style scoped>
.matrix{display:grid;grid-template-columns:1fr 1.5fr 1.5fr;gap:4px;text-align:center;margin:12px 0}
.matrix span{padding:6px 0}
.slot{background:var(--vp-c-bg);border-radius:5px}
.active{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);box-shadow:inset 0 0 0 1px var(--vp-c-brand-2);border-radius:4px;font-weight:700}
b.active{padding:1px 5px}
</style>
