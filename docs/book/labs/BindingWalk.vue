<script setup lang="ts">
import { computed, ref } from 'vue'

const flag = ref(true)
const x = ref(10)
const rows = computed(() => [
  { name: 'shadow', target: 2, result: x.value },
  { name: 'update', target: 1, result: flag.value ? 7 : x.value },
])
</script>

<template>
  <figure class="bindings">
    <div class="controls">
      <div role="group" aria-label="条件 c">
        <b>c</b>
        <button v-for="b in [true, false]" :key="String(b)" type="button"
          :aria-pressed="b === flag" @click="flag = b">{{ String(b) }}</button>
      </div>
      <div role="group" aria-label="传入的 x">
        <b>x</b>
        <button v-for="v in [10, 7, -3]" :key="v" type="button"
          :aria-pressed="x === v" @click="x = v">{{ v }}</button>
      </div>
    </div>
    <div aria-live="polite" aria-atomic="true">
      <div class="paths">
        <section v-for="row in rows" :key="row.name">
          <strong>{{ row.name }}({{ String(flag) }}, {{ x }})</strong>
          <div>入口　<span>#1 = {{ x }}</span></div>
          <div class="arm" :class="{ skipped: !flag }">
            <template v-if="flag">
              <div>{{ row.target === 2 ? '声明' : '更新' }}　<span :class="{ local: row.target === 2 }">#{{ row.target }} = 7</span></div>
              <div>outside 读 <span :class="{ local: row.target === 2 }">#{{ row.target }}</span>，记录 7</div>
            </template>
            <template v-else>跳过真分支，无调用</template>
          </div>
          <div>返回　<span>#1</span> 的值 <b class="result">{{ row.result }}</b></div>
        </section>
      </div>
      <figcaption v-if="!flag">两次都跳过写入，返回形参的初值。静态绑定的编号没有变。</figcaption>
      <figcaption v-else-if="x === 7">同样返回 7。换一个入口值，才能从结果区分这两次写入。</figcaption>
      <figcaption v-else>都读 #1 返回。shadow 的写入只改变了分支内的 #2。</figcaption>
    </div>
  </figure>
</template>

<style scoped>
.bindings { margin: 22px 0; background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider); border-radius: 14px; padding: 16px; font-size: 14px; line-height: 1.75; }
.controls, .controls div { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
.controls { gap: 8px 22px; margin-bottom: 12px; }
.controls b, strong, span, button { font-family: var(--vp-font-family-mono); }
button { background: var(--vp-c-bg); border: 1px solid var(--vp-c-divider); padding: 4px 10px; border-radius: 8px; min-width: 36px; }
button[aria-pressed="true"] { background: var(--vp-c-brand-3); color: white; border-color: transparent; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.paths { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 218px), 1fr)); gap: 10px; }
section { padding: 12px 14px; background: var(--vp-c-bg); border-radius: 10px; }
strong { display: block; margin-bottom: 6px; }
.arm { margin: 6px 0; padding: 4px 0 4px 12px; border-left: 2px solid var(--vp-c-divider); }
.skipped, figcaption { color: var(--vp-c-text-2); }
span { font-weight: 600; color: var(--vp-c-brand-1); }
span.local { color: var(--vp-c-warning-1); }
.result { font-size: 1.2em; }
figcaption { margin-top: 12px; }
</style>
