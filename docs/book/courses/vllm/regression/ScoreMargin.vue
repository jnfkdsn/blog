<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const options=[
 ['A 首次预测','6602',3.875,0.5,0.009081],['B 首次预测','12095',0.125,0.3125,0.007197],['A 续写','11',3.375,0.375,0.000074]]
const i=ref(1),b=computed(()=>options[i.value])
const scale=computed(()=>Math.max(b.value[2],2*b.value[3]))
</script>

<template>
<figure class="ve vc gen rgx" data-demo="ScoreMargin">
<div class="controls"><button v-for="([name],j) in options" :key="name" :aria-pressed="i===j" @click="i=j">{{name}}</button></div>
<div class="run"><span>原分差</span><div><i class="cool" :style="{width:100*b[2]/scale+'%'}"></i></div><b>{{b[2]}}</b></div>
<div class="run"><span>两倍误差</span><div><i class="hot" :style="{width:200*b[3]/scale+'%'}"></i></div><b>{{2*b[3]}}</b></div>
<div class="tape">TV 距离 {{b[4].toFixed(6)}} · 两次首选均为 {{b[1]}}</div>
<div aria-live="polite" class="readout">{{b[2]>2*b[3]?'即使首选下降、对手上升各达误差上界，首选仍会领先。':'误差上界无法保证顺序。实际最高分编号要从记录中另查。'}}</div>
<figcaption>比较 SE 和 AG 的完整词表行。每次选择按两条数值中较大的一条重新定标，长度只供同一组内比较。</figcaption>
</figure>
</template>
