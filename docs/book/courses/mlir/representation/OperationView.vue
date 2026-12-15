<script setup>
import { ref, computed } from 'vue'
const current = ref(0)
const views = [
  { label: '包含', lines: [1, 2, 3, 5], text: '进入 scf.if 的两个区域，能走访两侧的操作。最后一条 return 和 scf.if 在同一个外层块里。' },
  { label: '谁用 %x', lines: [2, 5], text: '真侧加法的左输入，假侧 yield 的唯一输入。它们都能直接引用入口参数。' },
  { label: '谁用 %r', lines: [6], text: 'return 直接用 scf.if 的结果。两条 yield 都没有 SSA 结果，不能从 return 直接沿使用关系找到它们。' },
  { label: '走真侧', lines: [0, 1, 2, 3, 6], text: '实参为 true, 10。加法得到 11，真侧交出 11，选择的结果由 return 交给调用者。' },
  { label: '走假侧', lines: [0, 5, 6], text: '实参为 false, 10。加法不执行。假侧交出 10，选择的结果由 return 交给调用者。' },
]
const view = computed(() => views[current.value])
const lines = [
  '%r = scf.if %c → i32',
  '常量 1 → %one',
  '加法 %x, %one → %inc',
  'yield %inc',
  '否则',
  'yield %x',
  'return %r'
]
</script>

<template>
  <figure class="op-view" aria-label="一份选择程序中的包含、引用与执行关系">
    <div class="tabs">
      <button v-for="(v,k) in views" :key="v.label" type="button" @click="current=k"
              :aria-pressed="current===k">{{ v.label }}</button>
    </div>
    <div class="listing">
      <div class="line" v-for="(line,k) in lines" :key="k"
        :class="{hit:view.lines.includes(k),nested:k>0&&k<6,split:k===4}">
        <span aria-hidden="true">{{ view.lines.includes(k) ? '●' : '' }}</span>{{ line }}
      </div>
    </div>
    <figcaption aria-live="polite">{{ view.text }}</figcaption>
  </figure>
</template>

<style scoped>
.op-view{margin:18px 0;padding:clamp(10px,3vw,18px);border-radius:14px;border:1px solid var(--vp-c-divider);font-size:14px}
.tabs{display:flex;gap:5px;flex-wrap:wrap}
button{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid var(--vp-c-divider);min-height:36px}
button[aria-pressed=true]{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);border-color:currentColor}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
.listing{margin:12px 0;line-height:1.95;font-family:var(--vp-font-family-mono);font-size:clamp(12px,3.2vw,14px)}
.line{color:var(--vp-c-text-2);border-left:2px solid transparent}
.nested{margin-left:1.6em;border-color:var(--vp-c-divider)}
.line span{display:inline-block;width:2em;text-align:center}
.split{border-top:1px dashed var(--vp-c-divider);font-size:12px;padding-left:0.3em}
.split span{width:1.8em}
.hit:not(.split){color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft);font-weight:600}
figcaption{color:var(--vp-c-text-1);line-height:1.8}
@media(max-width:480px){
  .tabs{display:grid;grid-template-columns:repeat(6,1fr)}
  .tabs button{grid-column:span 2;padding-inline:2px}
  .tabs button:nth-child(n+4){grid-column:span 3}
}
</style>
