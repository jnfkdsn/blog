<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const cases=[['solo',[17],0,29,'各观测点相同'],['n15',[15,17],1,29,'隐藏状态相同，词表中部分列不同'],['n16',[16,17],1,28.875,'首层降维投影'],['changed',[16,17],1,28.875,'首层降维投影'],['split',[7,9,17],2,28.875,'首层降维投影'],['equal',[17,17],1,28.875,'首层降维投影'],['first',[17,17],0,28.875,'首层降维投影'],['long63',[17,63],0,29.125,'首层 QKV 投影']]
const n=ref(2)
const d=computed(()=>cases[n.value])
const total=l=>l.reduce((a,b)=>a+b,0)
const take=computed(()=>d.value[1].map((_,i,lengths)=>total(lengths.slice(0,i+1))-1))
</script>

<template>
<figure class="ve" data-demo="Neighbors">
<div class="controls"><button v-for="(c,i) in cases" :key="c[0]" :aria-pressed="i===n" @click="n=i">{{c[0]}}</button></div>
<div aria-live="polite">
<div class="subtitle"><b>输入 {{total(d[1])}} 行</b>执行次序 · 各段长度</div>
<div class="strip" style="height:32px;text-align:center;color:var(--paper);line-height:32px"><span v-for="(l,i) in d[1]" :key="i" :class="i===d[2]?'history':'solid'" :style="{flex:l}">{{i===d[2]?'B ':''}}{{l}}</span></div>
<div class="box">送入词表投影的行 [{{take.join(', ')}}]<br/>B 末行 {{take[d[2]]}} → 预测行 {{d[2]}}<br/>12095 得 29 · 26081 得 {{d[3]}}</div>
<div class="line">相对单条 B 的首次观测差异<br/><b class="label">{{d[4]}}</b></div></div>
<figcaption>绿色是 B，蓝色为其他请求。比较 n16 和 split，两批的 B 都在第 32 行结束。图中差异以 solo 为参照，下表直接比较两批。</figcaption>
</figure>
</template>
