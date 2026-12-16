<script setup>
import {computed,ref} from 'vue'
const views=['源端自注意力','目标自注意力','交叉注意力']
const source=['the','crane','is','a','bird'], target=['始','那','只']
const index=ref(2), row=ref(1)
const queries=computed(()=>index.value===0?source:target)
const keys=computed(()=>index.value===1?target:source)
const visible=computed(()=>keys.value.slice(0,index.value===1?row.value+1:keys.value.length))
function choose(n){index.value=n; row.value=1}
</script>
<template>
  <figure class="lm-fig cross">
    <div class="choices">
      <button v-for="(v,i) in views" :key="v" type="button" :aria-pressed="index===i" @click="choose(i)">{{v}}</button>
    </div>
    <div class="axis">键和值来自{{index===1?'译文':'源句'}} · {{queries.length}} 行 × {{keys.length}} 列</div>
    <div class="matrix" :style="{gridTemplateColumns:'minmax(48px,1.4fr) repeat('+keys.length+',minmax(0,1fr))'}">
      <span>查询</span>
      <span v-for="key in keys" :key="key">{{key}}</span>
      <template v-for="(word,i) in queries" :key="word">
        <button type="button" :aria-pressed="i===row" @click="row=i">{{word}}</button>
        <span v-for="(key,j) in keys" :key="key" class="cell" :class="{chosen:i===row,blocked:index===1&&j>i}">{{index===1&&j>i?'×':'●'}}</span>
      </template>
    </div>
    <div aria-live="polite" class="answer">第 {{row}} 行「{{queries[row]}}」能读 {{visible.join(' · ')}}</div>
    <figcaption>点击左列选择查询。圆点表示允许读取，叉号表示禁止。显示的是可见范围，每个头实际分到的权重还要由分数决定。</figcaption>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.matrix{display:grid;gap:4px;text-align:center;align-items:center;margin:.75em 0;font-size:14px}
.axis{color:var(--quiet);font-size:14px}
.matrix button{padding:2px 0}
.cell{color:var(--quiet);background:var(--panel);display:grid;align-items:center;border-radius:5px;min-height:36px}
.cell.chosen{color:var(--teal);background:var(--faint);box-shadow:inset 0 0 0 1px currentColor}
.cell.blocked{color:var(--quiet);background:transparent;box-shadow:none}
@media(max-width:400px){.matrix{font-size:12px;gap:2px}}
</style>
