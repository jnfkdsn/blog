<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0)
const keys=['one0','one1','next0','pair0']
const row=computed(()=>[
 ['928','0','0','是','否','—','PIECEWISE',29],
 ['25','1','1','否','是','1','FULL',1],
 ['6602','16','16','是','是','1','FULL',1],
 ['16 + 17 项','两段从零开始','0、0','是','否','—','PIECEWISE',29]
][i.value])
</script>

<template>
<figure class="ve vc" data-demo="SingleRow">
<div class="controls"><button v-for="(s,j) in ['单项提示','解码一项','命中后补一项','两条长提示']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="box">
 <strong>{{keys[i]}} · 输入 {{row[0]}}　位置 {{row[1]}}</strong>
 <div class="grid"><div v-for="(s,k) in ['已处理的提示项','还在处理提示','可用解码图','统一查询长度']" :key="s" class="lane">{{s}}<span class="metric">{{row[k+2]}}</span></div></div>
 <div class="lane safe" aria-live="polite"><strong>{{row[6]}}</strong>　实际重放 {{row[7]}} 次</div>
</div>
<figcaption>前两项是同一条请求的连续两步。第三项来自另一条新请求，复用 A 的完整第一页。横线表示分派器未收到统一解码长度。</figcaption>
</figure>
</template>
