<script setup>
import './overlap.css'
import {ref,computed} from 'vue'
const rows=[[true,true,true,true],[false,false,true,true],[false,false,false,true],[false,false,false,true],[false,false,false,true]]
const i=ref(2), d=computed(()=>rows[i.value])
const val=x=>x?'已就绪':'尚未就绪'
</script>

<template>
<figure class="ve" data-demo="Streams">
<div class="controls"><button v-for="(_,j) in rows" :key="j" :aria-pressed="i===j" @click="i=j">批 {{j+1}}</button></div>
<div aria-live="polite">
<div class="box"><b>主计算流 · 采样产生 {{[6602,11,7728,11,323][i]}}</b></div>
<div class="split note">
<div class="pathway">
<div class="route">↓ 主计算流顺序</div>
<div class="box device">更新槽 3 的上次编号<br/>观察标记 {{val(d[1])}}</div>
<div class="route">↓</div><b class="label">{{i===4?'结束，无后继输入':'下批读槽 3 → 位置 '+(16+i)}}</b>
</div>
<div class="pathway">
<div class="route">↓ 复制流等待采样</div>
<div class="box">复制编号与有效项数<br/>复制事件 {{val(d[0])}}</div>
<div class="route">↓ Future 尚未完成</div>
<b class="focus">取回前 {{val(d[2])}}<br/>取回后 {{val(d[3])}}</b>
</div>
</div>
</div>
<figcaption>两条分支按依赖排列。中间两格取自采样调用返回后的连续查询，右下取自稍后的 result 调用两侧。观察标记由采集程序额外记录，各格不共用一条时间轴。</figcaption>
</figure>
</template>
