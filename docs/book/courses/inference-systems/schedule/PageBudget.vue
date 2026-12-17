<script setup>
import { ref, computed } from 'vue'
import '../performance/panels.css'
const h = ref(31)
const q = ref(2)
const own = ref(true)
const free = ref(1)
const budget = ref(2)
const extra = computed(()=>Math.ceil((h.value+q.value)/16)-Math.ceil(h.value/16))
const copy = computed(()=>Number(!own.value && h.value%16!==0))
const miss = computed(()=>[q.value>budget.value?'输入行不足':'',extra.value+copy.value>free.value?'空闲页不足':''].filter(Boolean))
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(s,j) in ['独占尾页','另有读者持有']" :key="s" :aria-pressed="own===!j" @click="own=!j">{{s}}</button>
      </div>
      <label>已算 {{h}} 个位置，新写位置 {{h}}–{{h+q-1}}
        <input type="range" min="28" max="32" v-model.number="h" aria-label="已算长度">
      </label>
      <label>本次追加 {{q}} 行
        <input type="range" min="1" max="4" v-model.number="q">
      </label>
      <div v-for="base in [16,32]" :key="base">
        <small>位置 {{base}}–{{base+15}} {{base===16 && copy?' · 需复制旧尾页的有效部分':''}}</small>
        <div class="cells">
          <span v-for="i in 16" :key="i" :class="{past:base+i<=h,added:base+i>h && base+i<=h+q}">
            {{base+i<=h?'旧':base+i<=h+q?'新':'·'}}
          </span>
        </div>
      </div>
      <div class="opts">剩余行数
        <button v-for="n in [1,2,4]" :key="n" :aria-pressed="budget===n" @click="budget=n">{{n}}</button>
      </div>
      <div class="opts">空闲页数
        <button v-for="n in [0,1,2]" :key="n" :aria-pressed="free===n" @click="free=n">{{n}}</button>
      </div>
      <div class="line" aria-live="polite"><span>{{q}} 行，跨界新增 {{extra}} 页，复制另需 {{copy}} 页</span>
        <output>{{miss.join('、')||'整段可以执行'}}</output></div>
    </div>
    <figcaption>首个整页省略。{{own ? "尾页独占，未用的槽可直接写入。" : "另一位读者仍持有旧页，写未满的尾页前要先复制。"}} 图中预览追加后的逻辑位置，资源不足时计划尚未执行。</figcaption>
  </figure>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:2px;margin:4px 0 8px}
.cells span{text-align:center;font-size:clamp(10px,2.5vw,13px);border-radius:3px;background:var(--vp-c-bg);line-height:2}
.cells .past{background:var(--vp-c-default-soft)}
.cells .added{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);font-weight:650}
</style>
