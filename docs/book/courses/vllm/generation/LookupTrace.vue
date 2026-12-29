<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const mode=ref(1)
const seq=['Berlin','·is','·the','·capital','·of','·Germany','.','·Paris','·is','·the','·capital']
const info=computed(()=>[[1,2,8,10],[1,3,8,11],[2,2,9,11]][mode.value])
</script>

<template>
<figure class="ve vc gen" data-demo="LookupTrace">
<div class="controls"><button v-for="(s,i) in ['采样前 · 两项','采样后 · 三项','采样后 · 两项']" :key="s" :aria-pressed="i===mode" @click="mode=i">{{s}}</button></div>
<div aria-live="polite">
<div class="trace"><span v-for="(tok,j) in seq.slice(0,info[3])" :key="j" :class="['slot',j>=info[2]?'sel':j>=info[0]&&j<info[0]+info[1]?'ok':j>=info[0]+info[1]&&j<info[0]+info[1]+2?'cut':'']"><small>{{j}}</small><br/>{{tok}}</span></div>
<div class="flow"><div class="lane">当前后缀　{{seq.slice(info[2],info[3]).join('')}}</div>
<div class="lane safe">匹配从位置 {{info[0]}} 开始，长度 {{info[1]}}</div>
<div class="lane warn">复制位置 {{info[0]+info[1]}} 起的两项　{{seq.slice(info[0]+info[1],info[0]+info[1]+2).join('')}}</div></div>
</div>
<figcaption>采样前的两项是查表时机的推演。实际提议采用采样后的最长匹配。</figcaption>
</figure>
</template>
