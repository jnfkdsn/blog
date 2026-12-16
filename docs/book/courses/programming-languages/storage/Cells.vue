<script setup>
import { computed, ref } from 'vue'
import runs from '../../../../../examples/programming-languages/semantics/results/effects.json'
const copy = ref(false)
const written = ref(false)
const row = computed(() => copy.value ? runs.copy : runs.share)
const cells = computed(() => written.value ? row.value.new : row.value.old)
const owners = computed(() => copy.value
  ? ['read 里的 p', 'q', '调用处的 p']
  : ['read 里的 p 和 q', '调用处的 p'])
</script>

<template>
  <figure class="cell-lab">
    <div class="line" role="group" aria-label="q 的来源">
      <span>绑定</span>
      <button :aria-pressed="!copy" @click="copy=false">q = p</button>
      <button :aria-pressed="copy" @click="copy=true">q = ref(!p)</button>
    </div>
    <div class="line" role="group" aria-label="执行时刻">
      <span>时刻</span>
      <button :aria-pressed="!written" @click="written=false">写入前</button>
      <button :aria-pressed="written" @click="written=true">q := 7 之后</button>
    </div>
    <div aria-live="polite">
      <div class="cell" v-for="(v,i) in cells" :key="i" :class="{target:i===row.target}">
        <span>{{ owners[i] }}</span><span>→</span><b>ℓ{{ i }}</b><strong>{{ v }}</strong>
        <small v-if="i===row.target">{{ written?'已经写入':'写入目标' }}</small>
      </div>
      <div class="answer" v-if="written">read 0 + !p = {{ cells[0] }} + {{ cells[cells.length-1] }} = <b>{{ row.value }}</b></div>
      <div class="answer" v-else>写入 q 时，read 会跟着看到 7 吗？</div>
    </div>
    <figcaption>每一行是一格独立的存储。左边列出能找到它的名字。</figcaption>
  </figure>
</template>

<style scoped>
.cell-lab{border:1px solid var(--vp-c-divider);padding:16px;margin:24px 0;border-radius:12px;background:var(--vp-c-bg);font-size:15px}
.line,.cell{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-bottom:9px}
.line span,figcaption{font-size:13px;color:var(--vp-c-text-2)}
button{background:var(--vp-c-bg-soft);padding:5px 12px;border-radius:6px;font:inherit}
button[aria-pressed=true]{color:var(--vp-button-brand-text);background:var(--vp-button-brand-bg)}
.cell{padding:12px;display:grid;grid-template-columns:minmax(7em,1fr) auto auto 2.5em 5em;background:var(--vp-c-bg-soft);border-left:4px solid transparent}
.target{border-color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.cell strong{text-align:center;font:600 17px var(--vp-font-family-mono)}
small,.answer b{color:var(--vp-c-brand-1)}
.answer{margin:12px 0 5px}
@media(max-width:550px){.cell-lab{padding:10px;font-size:14px}.cell{padding:8px;grid-template-columns:1fr auto auto 2.1em;gap:4px 9px}small{grid-column:1/-1}button{padding:6px 9px}}
</style>
