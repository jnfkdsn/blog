<script setup>
import "./decode.css"
import { ref, computed } from "vue"
import trace from "../../../../../examples/distributed-inference/decode/results/qwen.json"
const step=ref(0)
const batch=ref(0)
const now=computed(()=>trace.messages[step.value*2+batch.value])
const after=computed(()=>trace.messages[step.value*2+batch.value+2])
</script>
<template>
  <figure class="di" data-demo="BatchReturn">
<div class="choose"><button v-for="t in [0,1,2]" :key="t" :aria-pressed="step===t" @click="step=t">第 {{t}} 轮</button></div>
<div class="choose"><button v-for="(s,i) in ['甲批','乙批']" :key="s" :aria-pressed="batch===i" @click="batch=i">{{s}}</button></div>
<div v-for="(r,i) in now.rows" :key="r" class="state"><strong>{{r}}　输入 {{now.inputs[i]}}</strong>
<div class="flow"><span>{{i}} → {{i+2}} 激活</span><b>→</b><span :class="{mark:r[0]==='A',pick:r[0]!=='A'}">{{i+2}} → {{i}}　{{now.selected[i]}}</span></div>
{{r[0]==='A'?'A 已取消，收完丢弃':'写入 '+now.lengths[r[0]]+' 项，选出的词元还未写入'}}</div>
<div class="readout" aria-live="polite"><template v-if="after">下一轮 <span v-for="(r,i) in after.rows" :key="r">{{r}} 用 {{after.inputs[i]}}　</span></template><template v-else>本次记录到此结束，两个新编号尚未进入前向。</template></div>
<figcaption>每条线标出自己负责的行。两份反馈消息实际都含整批编号，首级按请求和位置取用。</figcaption>
  </figure>
</template>
