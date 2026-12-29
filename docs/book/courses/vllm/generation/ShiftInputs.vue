<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const i=ref(0)
const cases=[
 ['Paris',0,0,['capital','of','Germany'],'France',1],
 ['A',0,0,['1','2','3'],'4',0],
 ['B',4,3,['1','2','8'],'3',1],
 ['C',8,6,['1','9','3'],'2',2]]
const row=computed(()=>cases[i.value])
const n=computed(()=>3-row.value[5])
const valid=computed(()=>row.value[3].slice(0,n.value).concat(row.value[4]))
</script>

<template>
<figure class="ve vc gen" data-demo="ShiftInputs">
<div class="controls"><button v-for="(s,j) in cases" :key="j" :aria-pressed="i===j" @click="i=j">{{s[0]}} · 拒绝 {{s[5]}} 项</button></div>
<div aria-live="polite">
<div class="trace"><b>目标输入</b><span v-for="(s,j) in row[3]" :key="j" :class="['slot',j<n?'ok':'cut']">{{s}}<br/>{{j<n?'保留':'撤回'}}</span></div>
<div class="lane">最后选出 <b>{{row[4]}}</b>，接在 {{valid[n-1]}} 之后。</div>
<div class="trace"><b>独立模型</b><span v-for="j in 4" :key="j" :class="['slot',{sel:j===n+1}]">{{valid[j-1] || '占位'}}<br/><small>行 {{row[1]+j-1}}</small></span></div>
<div class="trace"><b>特征配对</b><span v-for="j in 3" :key="j" :class="['slot',{sel:j===n}]">{{j<=n?'h('+valid[j-1]+')':'空'}}<br/>{{valid[j] || '—'}}<br/><small>行 {{row[2]+j-1}}</small></span></div>
<div class="box">取分行　独立模型 {{row[1]+n}}　·　依赖目标特征 {{row[2]+n-1}}</div></div>
<figcaption>蓝线标出用来提议的行。Paris 单独一批。A、B、C 同批，各自的起点还受前面请求预留的行数影响。</figcaption>
</figure>
</template>
