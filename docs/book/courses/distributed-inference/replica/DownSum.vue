<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const mode=ref(0), j=ref(0)
const data=[[.7874776125,-.011231683,.093408838],[.1605469584,-.086565733,.029121164],[-.987027645,-.046137385,-.030887764]]
const row=computed(()=>data[j.value])
const val=(r)=>row.value[r+1]+(mode.value===1?row.value[0]:0)
const answer=computed(()=>row.value[0]+row.value[1]+row.value[2])
const result=computed(()=>mode.value===2?[row.value[0]+val(0),row.value[0]+val(1)]:[val(0)+val(1)+(mode.value===0?row.value[0]:0)])
</script>
<template>
  <figure class="di" data-demo="DownSum">
<div class="choose"><button v-for="i in [0,1,2]" :key="i" :aria-pressed="i===j" @click="j=i">分量 {{i}}</button></div>
<div class="state">两边持有相同的残差　{{row[0].toFixed(6)}}</div>
<div class="pair"><div v-for="r in [0,1]" :key="r">秩 {{r}} 的局部乘积<br><b>{{row[1+r].toFixed(6)}}</b></div></div>
<div class="choose"><button v-for="(label,i) in ['先归约再加','各加一次再归约','各自加，漏掉归约']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{label}}</button></div>
<div class="state" :class="mode?'bad':'active'">{{mode===2?'两侧分别得到':'两侧都得到'}} {{result.map(x=>x.toFixed(6)).join(' 和 ')}}</div>
<div class="readout" aria-live="polite">正确值 {{answer.toFixed(6)}}。{{['两个局部乘积和一份残差。','两边得到相同的错值，多加了一份残差。','下一层读到两份不同的隐藏状态。'][mode]}}</div>
<figcaption>小模型预填充末行的前三个分量。用记录中的局部贡献复算，显示到小数点后六位。</figcaption>
  </figure>
</template>
