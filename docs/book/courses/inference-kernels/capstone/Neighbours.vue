<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[33,6,0,0,"0.000370"],[49,4,1066,16,"0.000331"],[49,4,1066,16,"0.000331"],[39,5,1119,16,"0.000370"],[97,2,1061,16,"0.000384"],[145,2,1119,16,"0.000413"],[16,13,0,0,"0.000493"],[16,13,0,0,"0.000493"],[16,13,0,0,"0.000493"],[16,13,0,0,"0.000493"],[16,13,0,0,"0.000493"],[16,13,0,0,"0.000493"],[64,4,0,0,"0.000380"],[64,4,0,0,"0.000380"],[64,4,0,0,"0.000380"],[64,4,0,0,"0.000380"],[64,4,0,0,"0.000380"],[64,4,0,0,"0.000380"],[null,1,0,0,"0.000320"],[null,1,0,0,"0.000320"],[null,1,0,0,"0.000320"],[null,1,0,0,"0.000320"],[null,1,0,0,"0.000320"],[null,1,0,0,"0.000320"]]
const mode=ref(0), peer=ref(1)
const labels=['独跑','加 1025','1025 在前','加 256','加 4609','四条一起']
const r=computed(()=>data[6*mode.value+peer.value])
</script>
<template>
<figure class="ker cs-neighbours">
 <div class="panel">
  <div class="top">固定长请求，改变同批请求<span class="label">目标历史 193 页</span></div>
  <div class="options"><button v-for="(s,i) in ['自动','16 页','64 页','不切分']" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
<div class="options"><button v-for="(s,i) in labels" :aria-pressed="peer===i" @click="peer=i">{{s}}</button></div>
<div class="line"><span>目标行的页段</span><b>{{r[1]}} 段</b></div>
<div class="pages"><i v-for="i in r[1]" :key="i" :style="{flex:Math.min(r[0]||193,193-(i-1)*(r[0]||193))}"/></div>
<div class="metrics"><span>段宽上限<b>{{r[0]||'全长'}}</b></span><span>不同分量<b>{{r[2]}}</b></span><span>不同 LSE<b>{{r[3]}}</b></span></div>
  <div class="answer" aria-live="polite">与相同策略独跑相比，{{r[2]}} 个输出分量位模式不同。对 FP64 参考的最大绝对误差为 {{r[4]}}。</div>
 </div>
 <figcaption>条宽按逻辑页数分配，末页只有一个有效位置。四条一起指长请求和另外三条同时执行。更换策略也会更换独跑参照。</figcaption>
</figure>
</template>
<style scoped>
.pages{display:flex;gap:1px}.pages i{height:24px;background:var(--ac)}.pages i:nth-child(2n){opacity:.58}
</style>
