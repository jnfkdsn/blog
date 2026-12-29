<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const i=ref(2)
const runs=[
 {name:'逐词',rows:[45,3,3,3,3,3,3],delivery:[3,3,3,3,3,3,3]},
 {name:'同步投机',rows:[45,8,6,6,6,4,2],delivery:[3,6,3,3,3,2,1]},
 {name:'异步投机',rows:[45,9,9,9,9,6,3],delivery:[3,6,3,3,3,2,1]},
 {name:'放宽正则',rows:[45,9,9,9],delivery:[3,9,9,0]}]
// Prediction rows equal the gathered logits, including the three prompt tails.
const predictions=computed(()=>current.value.rows.map((n,j)=>j===0?3:n))
const current=computed(()=>runs[i.value])
const total=computed(()=>current.value.rows.reduce((a,b)=>a+b))
</script>

<template>
<figure class="ve vc gen" data-demo="WorkCount">
<div class="controls"><button v-for="(s,j) in runs" :key="j" :aria-pressed="i===j" @click="i=j">{{s.name}}</button></div>
<div aria-live="polite">
<div class="box">{{current.rows.length}} 次目标前向　·　{{total}} 行输入　·　{{predictions.reduce((a,b)=>a+b)}} 行预测</div>
<div class="trace" v-for="(n,j) in current.delivery" :key="j"><span>轮 {{j+1}}</span>
<div style="flex:1">
<i class="bar" :style="{width:(predictions[j]/9*100)+'%'}"/>
<i class="bar good" :style="{width:n/9*100+'%'}"/></div>
<span>{{predictions[j]}} 行预测 · 交付 {{n}}</span>
</div>
<div class="stop" v-if="i===3">第四轮发生了计算，三条请求都已结束。</div>
</div>
<figcaption>每轮蓝线是预测行数，绿线是交付项数，两者采用相同尺度。第四组改变了语法，单独用来观察提前提交的代价。</figcaption>
</figure>
</template>
