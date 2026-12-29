<script setup>
import './overlap.css'
import {ref,computed} from 'vue'
const mode=ref(0), i=ref(1)
const runs=[
 [['抢占前',128,128,64,0,1,'Q 提示的后 64 行还在途。'],['抢占后',128,0,64,64,0,'8 页归还。运行器还要接收移除 Q 的通知。'],['旧结果到达',129,0,0,0,0,'收到 198，交付一次。保持重置后的进度。'],['恢复',129,129,1,0,1,'命中 128 项，重建槽，读位置 128 的 198。']],
 [['重置前',16,16,16,0,1,'A 的首批已提交。'],['重置后',16,0,16,16,0,'旧结果标为丢弃。'],['重新安排',16,16,32,16,1,'16 行旧输入与 16 行新输入同时在途。'],['旧结果到达',16,16,16,0,1,'旧 6602 被丢弃。新占位仍在。'],['新结果到达',17,17,1,0,1,'又安排了一行解码。新 6602 被交付。']]
]
const d=computed(()=>runs[mode.value][i.value])
const names=['已知','已安排','在途行','其中旧行','占位']
</script>

<template>
<figure class="ve" data-demo="Stale">
<div class="controls"><button v-for="(name,m) in ['Q · 容量抢占','A · 强制重置']" :key="name" :aria-pressed="m===mode" @click="mode=m;i=1">{{name}}</button></div>
<div class="controls"><button v-for="(r,k) in runs[mode]" :key="k" :aria-pressed="k===i" @click="i=k">{{r[0]}}</button></div>
<div aria-live="polite">
<div class="amounts"><div v-for="(name,k) in names" :key="name" class="box">{{name}}<b class="stat" :class="{extra:k===3}">{{d[k+1]}}</b></div></div>
<div class="subtitle"><span class="extra">旧 {{d[4]}} 行</span><span class="focus">当前 {{d[3]-d[4]}} 行</span></div>
<div class="strip"><span v-if="d[4]" class="accent" :style="{flex:d[4]}"/><span v-if="d[3]>d[4]" class="solid" :style="{flex:d[3]-d[4]}"/></div>
<div class="hint">{{d[6]}}</div></div>
<figcaption>pressure 和 reset 两次实测。色带只表示当前在途行数的构成。旧行已经包含在总数里。没有在途行时整条留空。</figcaption>
</figure>
</template>
