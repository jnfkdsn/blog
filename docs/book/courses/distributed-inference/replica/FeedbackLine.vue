<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const round = ref(1), pair = ref(false)
const tokens = [576,3538,702,264]
const sent = computed(()=>pair.value ? 2*Math.floor(round.value/2) : round.value)
</script>
<template>
  <figure class="di" data-demo="FeedbackLine">
<div class="choose">
  <button v-for="n in 4" :key="n" @click="round=n" :aria-pressed="round===n">第 {{n}} 次</button>
  <button :aria-pressed="pair" @click="pair=!pair">两项一起发送</button>
</div>
<div class="state">本轮输入　{{round===1?'提示的全部 27 项':tokens[round-2]+'，位置 '+(25+round)}}</div>
<div class="pair">
 <div>每层历史　<b>{{26+round}} 项</b><br>位置 0…{{25+round}}</div>
 <div class="active">末行选出　<b>{{tokens[round-1]}}</b><br>将占位置 {{26+round}}</div>
</div>
<div class="tiles"><span v-for="(id,i) in tokens" :key="i" :class="{active:i===round-1}">{{i<round?id:'—'}}<br>{{i>=round?'待生成':i===round-1?'未输入':'已输入'}}</span></div>
<div class="readout" aria-live="polite">已交付 {{sent}} 项{{sent?'　'+tokens.slice(0,sent).join('、'):''}}。{{sent<round?'最近的一项暂存。':'本次选择已发送。'}}</div>
<figcaption>词元来自两进程实测。图中可改变交付策略，忽略网络时间，停在每次选择与发送之后。</figcaption>
  </figure>
</template>
