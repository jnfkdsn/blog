<script setup>
import {ref,computed} from 'vue'
const i = ref(25)
const banks=[2,8,14,20]
const searches=[...banks,24,28,32,36]
const latest=layers=>layers.filter(l=>l<=i.value).at(-1)
const source=computed(()=>latest(banks))
const picker=computed(()=>latest(searches))
const mode=l=>l<2?'局部':banks.includes(l)?'Full':searches.includes(l)?'Reindex':'Reuse'
</script>

<template>
  <figure class="ced-figure atlas">
    <div class="strip">输入编号 → 词嵌入 → 四条残差流</div>
    <template v-for="(name,k) in ['因果编码器','解码器']" :key="name">
      <div v-if="k" class="join">↓　编码器末端的四条流和读取系数　↓</div>
      <div class="label"><b>{{name}}</b><span class="cap">{{ k ? '第 20 层写入全局记忆' : '第 1、14 层加入短语记忆' }}</span></div>
      <div class="grid">
        <button v-for="n in Array.from({length:20},(_,j)=>j+20*k)" :key="n" type="button"
          :aria-pressed="n===i" :aria-label="'第 '+n+' 层，'+mode(n)"
          :class="{bank:banks.includes(n),search:searches.includes(n)&&!banks.includes(n)}"
          @click="i=n">{{n}}</button>
      </div>
    </template>
    <div class="legend">实线框 · 写入全局 KV　　虚线框 · 重新索引</div>
    <div class="strip">↓　四路合并 → 词表投影 → 下一编号</div>
    <div aria-live="polite" class="detail">
      <b>第 {{i}} 层　{{mode(i)}}</b>
      <div class="from">
        <span>主查询与窗口<strong>第 {{i}} 层</strong></span>
        <span>全局内容<strong>{{source===undefined?'无':'第 '+source+' 层'}}</strong></span>
        <span>选中位置<strong>{{picker===undefined?'无':'第 '+picker+' 层'}}</strong></span>
      </div>
      <div v-if="i<2">本层只从自己的局部窗口读取。</div>
      <div v-else-if="i<20">每两个位置合成一项。第 {{source}} 层写入并选择，直到下一份全局记忆接替它。</div>
      <div v-else-if="i===20">每个位置写一项，同时为后面的索引层准备候选范围。</div>
      <div v-else-if="i<24">沿用第 20 层选中的全局位置，重新计算主注意力权重。</div>
      <div v-else>第 {{picker}} 层在第 20 层给定的范围内重选。第 {{i}} 层用自己的主查询读取。</div>
    </div>
    <figcaption>点选任意层，查看同一行查询从哪里读取历史。每一层都先做注意力，再用专家前馈更新四条流。</figcaption>
  </figure>
</template>

<style src="./trace.css"></style>
<style scoped>
.label {display:flex;justify-content:space-between;gap:4px;margin:10px 0 6px;flex-wrap:wrap}
.grid {display:grid;grid-template-columns:repeat(10,1fr);gap:5px}
.grid button {padding:0;min-width:0}
.grid .bank {border:2px solid var(--vp-c-brand-1)}
.grid .search {border:2px dashed var(--vp-c-text-2)}
.grid button[aria-pressed=true]{outline:2px solid var(--vp-c-brand-1);outline-offset:1px}
.join,.legend {font-size:.81rem;text-align:center;color:var(--muted);padding:10px 0 4px}
.legend {padding-bottom:9px}
.detail {border-top:1px solid var(--vp-c-divider);margin-top:12px;padding-top:10px}
.from {display:grid;grid-template-columns:repeat(3,1fr);gap:4px;text-align:center;margin:8px 0}
.from span {padding:6px 1px;background:var(--tone);border-radius:6px}
.from strong {display:block;color:var(--vp-c-brand-1)}
@media(max-width:475px){.grid{grid-template-columns:repeat(5,1fr)}.join,.legend{font-size:.76rem}}
</style>
