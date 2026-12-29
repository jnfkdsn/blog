<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const step=ref(0),wrong=ref(false)
const state=computed(()=>[
 {order:['free','number','word'], take:[1,5,13],word:'c · ca · cat · car',num:'8'},
 {order:['word','free','number'],take:[0,1,2],word:'a · at · ar',num:'9'}
][step.value])
const rows=computed(()=>state.value.order.map((id,i)=>{
 const from=wrong.value?['word','number'][i]||'free':id
 return {id, bad:from!==id,src:from, text:from==='word'?state.value.word:from==='number'?state.value.num:'保留全部列'}
}))
</script>

<template>
<figure class="ve vc gen" data-demo="MaskOrder">
<div class="controls"><button v-for="(b,i) in ['提示末行','第二次预测']" :key="b" :aria-pressed="step===i" @click="step=i">{{b}}</button></div>
<div class="trace"><b>主机掩码</b><span class="chip">0　word</span><span class="chip">1　number</span></div>
<div class="controls"><button :aria-pressed="!wrong" @click="wrong=false">按请求 ID</button><button :aria-pressed="wrong" @click="wrong=true">从第零行覆盖</button></div>
<div class="flow" aria-live="polite">
<div v-for="(r,i) in rows" :key="r.id" :class="['lane',r.bad?'warn':'safe']">
模型输入行 {{state.take[i]}} → 预测行 {{i}} · <b>{{r.id}}</b>
<div :class="r.bad?'stop':'pass'">{{r.bad?'错配 · ':''}}{{r.src==='free'?'无掩码':r.src+' 的掩码'}}　{{r.text}}</div>
</div></div>
<figcaption>从第零行覆盖是人为制造的错配。第二次预测固定使用真实的第一轮输出，方便单独检查行序。</figcaption>
</figure>
</template>
