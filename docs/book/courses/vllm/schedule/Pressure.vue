<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const step=ref(2)
const pages=[...Array(17)].map((_,i)=>i+1)
const rows=[
  ['第 1 轮',8,4,'P 算 128 行，Q 算 64 行。Q 本轮末尾还没有到提示末端。'],
  ['第 2 轮',9,8,'P 先分到页 13，Q 再取 14–17。Q 的位置 128 仍是新输出，尚未作为输入。'],
  ['第 3 轮申请',9,8,'P 能在页 13 继续写。Q 需要另一张新页，空闲数为零，申请失败。'],
  ['第 3 轮抢占后',9,0,'Q 交还八张页。第 3 轮只执行 P，不立即尝试让 Q 重进。']]
const row=computed(()=>rows[step.value])
function owner(n){if(n<=8||n===13 && row.value[1]===9)return 'P'; if(n>=9 && n<=12 && row.value[2] || n>=14 && row.value[2]===8)return 'Q';return '空'}
</script>
<template>
  <figure class="ve" aria-label="P 和 Q 从首次分配到抢占的物理页">
    <div class="controls">
      <button v-for="(r,i) in rows" :key="i" type="button" :aria-pressed="i===step" @click="step=i">{{r[0]}}</button>
    </div>
    <div class="dim">物理页号与当前持有者。页 0 保留，未画出。</div>
    <div class="tiles pressure">
      <span v-for="n in pages" :key="n" :class="{used:owner(n)==='P',tint:owner(n)==='Q',chosen:n===13 && step>0}">
        <small>{{n}}</small><b>{{owner(n)}}</b>
      </span>
      <span v-if="step===2" class="evicted"><small>缺页</small><b>Q</b></span>
    </div>
    <div class="subtitle" aria-live="polite"><b class="label">P 占 {{row[1]}} 页</b><b class="focus">Q 占 {{row[2]}} 页</b><b>空闲 {{17-row[1]-row[2]}} 页</b></div>
    <figcaption>{{row[3]}} {{step===2?'额外的缺页格只表示需求。':''}}</figcaption>
  </figure>
</template>
<style scoped>.ve .tiles.pressure{grid-template-columns:repeat(9,minmax(0,1fr))}@media(max-width:500px){.ve .tiles.pressure{grid-template-columns:repeat(6,minmax(0,1fr))}}</style>
