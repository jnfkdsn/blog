<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data={"w4":"+·−+·+−−−+·+−+++−−−−×+−·−−·↗·×·+·−+−+++×","keep":"+·−+·+−+−−·+−+++−+−−×+−·+−·↗···+·++++++·","first":"+×−+·+−+−+·+−+++++−+×+−↗+−·×××·+·++−+++·","w8":"+·++·+−−++·+++++−+−+·++·+−··×··+·++−+++·","kv":"+·−+↗−++++↗+−+++++−−↗++·++·×·×·+·+−++++·","split":"+·++·+++++·+++++++++·++·++·····+·++++++·","send":"+·++·++−++·+++++++++·++·++··×··+·−+++++·"}
const name=ref('kv')
const labels={w4:'四位',keep:'保留敏感层',first:'保留前三层',w8:'八位',kv:'两位历史',split:'仅拆段',send:'传输八位'}
const d=computed(()=>data[name.value])
const count=s=>d.value.split(s).length-1
</script>
<template>
<figure class="ker pr-score">
 <div class="panel">
  <div class="top">同一批 40 道两级查表题<span class="label">每格一题 · 与 FP16 配对</span></div>
  <div class="options"><button v-for="(label,k) in labels" :key="k" @click="name=k" :aria-pressed="name===k">{{label}}</button></div>
  <div class="matrix"><span v-for="(s,i) in d" :key="i" :class="{loss:s==='−',gain:s==='↗',same:s==='+'}">{{s}}</span></div>
  <div class="note">+ 都对　− 对变错　↗ 错变对<br>· 都错且首选相同　× 都错且首选不同</div>
  <div class="answer" aria-live="polite">{{labels[name]}}答对 {{count("+")+count("↗")}} 题。原先答对的 28 题中错了 {{count("−")}} 题，原先答错的 12 题中改对 {{count("↗")}} 题。首选共变化 {{count("−")+count("↗")+count("×")}} 次。</div>
 </div>
 <figcaption>每行是一个批次，五个批次对应种子 4931 到 4935。切换方案时题目顺序固定。</figcaption>
</figure>
</template>
<style scoped>
.matrix{display:grid;grid-template-columns:repeat(8,1fr);gap:4px}.matrix span{text-align:center;background:var(--vp-c-bg-soft);border-radius:5px;font-weight:bold;font-size:16px;padding:3px}.matrix .loss{background:var(--warm);color:var(--amber)}.matrix .same,.matrix .gain{color:var(--ac);background:var(--tile)}.matrix .gain{outline:1px solid var(--ac)}
</style>
