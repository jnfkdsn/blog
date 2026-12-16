<script setup>
import {computed,ref} from 'vue'
import './panels.css'
const first = ref(4)
const width = ref(2)
const count = computed(()=>6/width.value)
const pages = computed(()=>[first.value,6-first.value].flatMap((len,r)=>
  Array.from({length:Math.ceil(len/width.value)},(_,i)=>({
    name:r===0?'A':'B', used:Math.min(width.value,len-width.value*i)
  }))))
</script>
<template>
  <figure class="perf pages">
    <div class="sheet">
      <div class="opts"><b>页长</b>
        <button v-for="n in [1,2,3]" type="button" :key="n" :aria-pressed="width===n" @click="width=n">{{n}} 个位置</button>
      </div>
      <label class="line">
        <strong>A 有 {{first}} 项</strong><strong>B 有 {{6-first}} 项</strong>
        <input aria-label="固定总数为六，改变 A 的长度" type="range" min="1" max="5" v-model.number="first">
      </label>
      <div class="allocation">
        <div v-for="(p,j) in pages" :key="j" class="page" :class="{short:j>=count}">
          <div class="slots">
            <span v-for="s in width" :key="s" :class="s<=p.used?p.name:''">{{s<=p.used?p.name:'空'}}</span>
          </div>
          <small>{{j>=count?'缺一页':'页 '+(j+1)}}</small>
        </div>
      </div>
      <div class="line" aria-live="polite">
        <span>需要 {{pages.length}} 页，池中有 {{count}} 页</span>
        <output>{{pages.length>count?'容量不足':'恰好放下'}}</output>
      </div>
    </div>
    <figcaption>数据区固定为六个槽。虚线框是还需要申请的页。先将 A 调到 3，再改页长，观察空位出现在哪里。</figcaption>
  </figure>
</template>
<style scoped>
.allocation,.slots{display:flex;align-items:center;gap:4px}
.allocation{flex-wrap:wrap;gap:10px;margin:20px 0}
.page{border:1.5px solid var(--vp-c-divider);border-radius:7px;padding:5px;text-align:center}
.page.short{border:2px dashed var(--vp-c-warning-1)}
.page small{color:var(--vp-c-text-2)}
.slots span{background:var(--vp-c-bg);color:var(--vp-c-text-2);display:block;width:2.3em;line-height:2.5em;border-radius:4px;font-weight:600}
.slots .A{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.slots .B{color:var(--vp-c-warning-1);background:var(--vp-c-warning-soft)}
</style>
