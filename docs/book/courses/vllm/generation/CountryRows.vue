<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const view=ref(0)
const selected=computed(()=>[
 {txt:'预测行 0 比较输入行 1 的编号 315，接受 of。',active:0},
 {txt:'预测行 1 拒绝编号 9856，选择 9625。末行的条件已失效。',active:1},
 {txt:'用 France 重写位置 12，再预测句点。',active:2}
][view.value])
</script>

<template>
<figure class="ve vc gen" data-demo="CountryRows">
<div class="controls"><button v-for="(s,i) in ['验证 of','验证国家名','下一轮重写']" :key="i" :aria-pressed="view===i" @click="view=i">{{s}}</button></div>
<div aria-live="polite">
<div class="lanes"><div v-for="(s,i) in ['capital','of',view===2?'France':'Germany']" :key="i" :class="{active:selected.active===i}"><small>位置 {{10+i}}</small><br/><b>{{s}}</b><br/>↓<br/>{{['of','France','.'][i]}}<br/><small>预测</small></div></div>
<div class="box">{{selected.txt}}</div>
<div class="flow">
<div class="lane warn">已算过 Germany　41.47%<i class="bar bad" style="width:41.47%"/></div>
<div v-if="view===2" class="lane safe">重算为 France　96.52%<i class="bar good" style="width:96.52%"/></div>
</div></div>
<figcaption>每列上方是输入，下方是它预测的下一项。条形长度表示屏蔽前句点的概率。重写时保留前两列作参照。</figcaption>
</figure>
</template>
