<script setup>
import {ref,computed} from 'vue'
import './diagrams.css'
const step=ref(1)
const phase=[['B:14','', 'A:15'],['B:16','B:1','A:16'],['','','A:16'],['C:3','A:1','A:16']]
const messages=[
 '页 1 空闲。A 的末页还剩一槽，B 的末页还剩两槽。',
 'B 的第 17 个位置写入页 1 槽 0。A 的页 2 和 B 的页 0 都正好写满。',
 'B 的最后一次读取已经结束，旧页 0、1 回池。旧内容尚未清除。',
 'C 先申请页 0。A 取得页 1，写入自己的位置 16。页 0 还有 13 个槽不属于 C。']
const pages=computed(()=>phase[step.value].map((key,p)=>{
 const [owner,num]=key.split(':')
 return {owner,len:Number(num||0),old:step.value>=2 && p!==2 ? (p===0?16:1):0}
}))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">请求退出前后，三张物理页如何交接</div>
  <div class="controls"><button v-for="(text,i) in ['追加前','第一轮完成','B 退出','第二轮完成']" @click="step=i" :aria-pressed="step===i">{{text}}</button></div>
  <div v-for="(page,p) in pages" class="page">
    <div class="readout"><b>页 {{p}}</b><span>{{page.owner||'空闲'}} · {{page.len}} / 16</span></div>
    <div class="slots"><span v-for="i in 16" :class="{used:i<=page.len, stale:i>page.len&&i<=page.old}">{{i<=page.len?page.owner:i<=page.old?'旧':'·'}}</span></div>
  </div>
  <div class="result" aria-live="polite">{{messages[step]}}</div>
 </div>
 <figcaption>每行从左到右是槽 0–15。字母标出当前可读内容，“旧”表示尚未覆盖、已从可见集合移除的 B 的数据。</figcaption>
</figure>
</template>
<style scoped>
.slots {display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:2px}
.slots span {background:var(--box);text-align:center;font:12px/26px var(--vp-font-family-mono);border-radius:3px}
.slots .used {background:var(--sel);color:var(--tone);font-weight:700}
.slots .stale {color:var(--quiet);background:var(--vp-c-default-soft)}
.page .readout {margin:8px 0 4px}
@media(max-width:390px){.slots{gap:1px}.slots span{font-size:10px}}
</style>
