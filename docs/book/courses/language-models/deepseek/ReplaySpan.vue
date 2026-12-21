<script setup>
import {computed,ref} from 'vue'
const width=ref(4)
const count=ref(4)
const need=computed(()=>1+3*(width.value-1))
const cutoff=computed(()=>10-count.value)
const deficit=computed(()=>Math.max(need.value-count.value,0))
</script>
<template>
  <figure class="ced-figure">
    <div class="switches">
      <button v-for="w in [2,3,4]" :key="w" type="button" :aria-pressed="width===w"
        @click="width=w;count=w">窗口 {{w}}</button>
    </div>
    <label>重放最后 <b>{{count}}</b> 个位置
      <input v-model.number="count" type="range" min="1" max="10" aria-label="重放长度">
    </label>
    <div class="cap">从第 3 层末行倒推　·　全局记忆保持完整</div>
    <div class="board" aria-hidden="true">
      <div v-for="(name,d) in ['层 3','层 2','层 1','输入']" :key="name" class="line">
        <span>{{name}}</span>
        <span v-for="p in 10" :key="p" class="cell"
          :class="{on:10-p<=d*(width-1),lost:p<=cutoff&&10-p<=d*(width-1),edge:p===cutoff+1}">
          {{10-p>d*(width-1)?'':p<=cutoff?'×':p-1}}
        </span>
      </div>
    </div>
    <div class="strip" aria-live="polite">
      <b>依赖范围　1 + 3 × {{width-1}} = {{need}} 个位置</b>
      <div>{{deficit?'左端还缺 '+deficit+' 行输入，不能保证末行相同。':'最后一行所需的局部路径都已覆盖。'}}</div>
    </div>
    <figcaption>竖线标出重放起点。数字是需要计算且位于重放区间内的位置，× 表示缺少的位置。某行虽然参与了计算，下层缺失的邻居仍可能影响它。</figcaption>
  </figure>
</template>
<style src="./trace.css"></style>
<style scoped>
label {display:flex;gap:5px;align-items:center;flex-wrap:wrap;margin:12px 0}
input {min-width:90px;flex:1;margin:0 7px;accent-color:var(--vp-c-brand-1)}
.board {margin:12px 0}
.line {display:grid;grid-template-columns:1.7fr repeat(10,1fr);gap:4px;align-items:center;min-height:40px}
.cell {background:var(--tone);border-radius:4px;text-align:center;position:relative;line-height:32px;height:32px}
.on {background:var(--ink);color:#fff}
.lost {background:var(--gold);color:#fff}
.edge::before {content:'';position:absolute;left:-3px;top:-5px;height:42px;width:2px;background:var(--vp-c-text-1)}
@media(max-width:430px){.line{gap:3px;font-size:.74rem}.edge::before{left:-2px;width:1px}}
</style>
