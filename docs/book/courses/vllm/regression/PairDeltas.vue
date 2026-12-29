<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const cases=['A 和 B','42 行','43 行','65 行','86 行']
const separate=[-0.874,-1.16,-1.87,-2.35,-2.26]
const paired=[0.787,0.556,-0.352,0.527,0.182]
const fast=[4,4,15,5,11]
const i=ref(0), changed=computed(()=>[0,1,3].includes(i.value))
const bars=computed(()=>[['独立进程',separate[i.value]],['逐对相减',paired[i.value]]])
</script>

<template>
<figure class="ve vc gen rgx" data-demo="PairDeltas">
<div class="controls"><button v-for="(s,j) in cases" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="tape">{{changed?'首批从分段重放改为直接调用':'两边都使用同一分段图'}} · 单位 ms</div>
<div class="run" v-for="[s,x] in bars" :key="s"><span>{{s}}</span><div style="background:linear-gradient(to right,var(--panel) 49.7%,currentColor 49.7% 50.3%,var(--panel) 50.3%)"><i :class="x<0?'cool':'hot'" :style="{marginLeft:50+Math.min(x,0)*20+'%',width:Math.abs(x)*20+'%'}"></i></div><b>{{x>0?'+':''}}{{x.toFixed(2)}}</b></div>
<div class="readout" aria-live="polite">24 对中，Guard 首项更快 {{fast[i]}} 次。{{changed?'这一组改变了首批的重放方式。':'路径没有改变，这一差异提醒我们仍有开销和波动。'}}</div>
<figcaption>Guard 减 AG。向左代表首项提前，向右代表更晚。上方相减两个进程各自的中位数，下方取同一引擎内逐对差值的中位数。</figcaption>
</figure>
</template>
