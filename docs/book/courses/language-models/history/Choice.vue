<script setup>
import {computed,ref} from 'vue'
import './figures.css'
const source=[9,2,7,6,5,4,1]
const later=[1,8,3,7,10,2,6]
const limit=ref(3)
const positions=[0,1,2,3,4,5,6]
const blocks=computed(()=>[0,1,2,3].sort((a,b)=>score(b)-score(a)).slice(0,limit.value))
function score(b){return b===3?Infinity:Math.max(...source.slice(2*b,2*b+2))}
const eligible=computed(()=>positions.filter(i=>blocks.value.includes(Math.floor(i/2))))
function pick(scores,eligible){return [...eligible].sort((i,j)=>scores[j]-scores[i]).slice(0,2)}
const own=pick(source,positions)
const chosen=computed(()=>pick(later,eligible.value))
</script>
<template>
  <figure class="hist-figure">
    <strong>七个位置，每块两项，主注意力最多读两项</strong>
    <div class="controls" role="group" aria-label="候选块预算">
      <span>候选预算</span>
      <button v-for="n in [2,3,4]" :key="n" :aria-pressed="n===limit" @click="limit=n">{{n}} 块</button>
    </div>
    <div class="strip header"><span v-for="i in positions" :key="i">{{i}}</span></div>
    第 20 层的分数，实线框为该层选择
    <div class="strip"><span v-for="i in positions" :key="i" class="tile" :class="{on:own.includes(i)}">{{source[i]}}</span></div>
    给后层的候选块
    <div class="strip"><span v-for="b in [0,1,2,3]" :key="b" class="tile" :class="{near:blocks.includes(b)}"
      :style="{gridColumn:b===3?'span 1':'span 2'}">{{ b===3?'必留':(blocks.includes(b)?'留':'舍')+' · '+score(b) }}</span></div>
    第 24 层的分数，划掉的项不能入选
    <div class="strip"><span v-for="i in positions" :key="i" class="tile" :class="{on:chosen.includes(i),cut:!eligible.includes(i)}">{{later[i]}}</span></div>
    <div class="summary" aria-live="polite">第 20 层自己读位置 {{own.join('、')}}。第 24 层按得分选出位置 {{chosen.join('、')}}，第 25 层沿用相同下标。</div>
    <figcaption>改变候选预算只影响后层。最上方是位置编号。图中列的是合成分数，省略了局部窗口。</figcaption>
  </figure>
</template>
<style scoped>
.strip{grid-template-columns:repeat(7,1fr)}
.header{font-size:.8rem}
.cut{text-decoration:line-through 2px;color:var(--vp-c-text-3)}
.tile:not(.near):not(.on){border-style:dashed}
</style>
