<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const n=ref(1),wrong=ref(false)
const order=computed(()=>{const d=Array.from({length:n.value},(_,i)=>'D'+i);return wrong.value?['T',...d]:[...d,'T']})
</script>

<template>
<figure class="ve" data-demo="Order">
<div class="controls"><button v-for="i in [1,8]" :key="i" @click="n=i" :aria-pressed="n===i">{{i}} 条验证</button></div>
<div class="controls"><button v-for="(label,i) in ['发布版排序','仅按长度升序']" :key="label" @click="wrong=!!i" :aria-pressed="wrong===!!i">{{label}}</button></div>
<div aria-live="polite">
<div class="track"><b>首段长度 {{wrong?1:2}}</b>遇到第一条长度不同的请求就切分</div>
<div class="strip" style="min-height:34px"><span v-for="(q,i) in order" :key="q" :style="{flex:q==='T'?1:2,color:'var(--paper)',textAlign:'center',lineHeight:'34px',fontSize:'12px'}" :class="i<(wrong?1:n)?'history':'solid'">{{q}}</span></div>
<div class="pair"><div class="box"><b class="label">解码段</b><br/>{{wrong?1:n}} 条 · {{wrong?1:2*n}} 行</div><div class="box"><b class="focus">预填充段</b><br/>{{wrong?n:1}} 条 · {{wrong?2*n:1}} 行</div></div>
<div class="line" :class="wrong?'extra':'label'">T 进入{{wrong?'解码段，所有验证请求落到后段。':'预填充段，验证请求都留在前段。'}}</div></div>
<figcaption>等长分段规则，阈值为 2。D 每条两行，T 一行。两种样本均来自发布版分类函数的 CPU 复算。</figcaption>
</figure>
</template>
