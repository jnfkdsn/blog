<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const who=ref(2),again=ref(false)
const val=computed(()=>who.value===2 ? {names:'16 与 195',ae:'18.25 / 18.25',ag:'18.125 / 18.25',a:16,b:195,p:again.value?'192 / 192':'149 / 192'}:
{names:'18 与 19',ae:again.value?'17.375 / 17.375':'17.375 / 17.5',ag:'17.375 / 17.375',a:again.value?18:19,b:18,p:again.value?'82 / 128':'4 / 4'})
</script>

<template>
<figure class="ve vc gen rgx" data-demo="FirstDifference">
<div class="controls"><button v-for="s in [2,1]" :key="s" :aria-pressed="who===s" @click="who=s">请求 {{s}}</button></div>
<div class="controls"><button :aria-pressed="!again" @click="again=false">原批次</button><button :aria-pressed="again" @click="again=true">历史改作提示</button></div>
<div class="tape">分数按编号 {{val.names}} 排列</div>
<div class="trace"><b>AE</b><span class="slot">{{val.ae}}</span><strong>→ {{val.a}}</strong></div>
<div class="trace"><b>AG</b><span class="slot">{{val.ag}}</span><strong>→ {{val.b}}</strong></div>
<div class="readout" aria-live="polite">执行行数（AE / AG）为 {{val.p}}。{{val.a===val.b?'两次都遇到并列，首选相同。':'两次贪心选择仍有分歧。'}}</div>
<figcaption>两条请求分别固定在第一次分叉之前。第二种执行重新构造历史，批次组成与分块都允许改变。只列出竞争首位的两个编号。</figcaption>
</figure>
</template>
