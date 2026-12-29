<script setup>
import './overlap.css'
import {computed,ref} from 'vue'
const mode=ref(2),t=ref(7)
const queued=computed(()=>mode.value===2)
const released=computed(()=>!queued.value || t.value===8)
</script>

<template>
<figure class="ve" data-demo="Fence">
<div class="controls"><button v-for="(name,i) in ['本地有序','已确认至 6','仍有第 7 批']" :key="i" :aria-pressed="i===mode" @click="mode=i">{{name}}</button></div>
<div class="box">提出释放时　已提交 8，已处理 6<br/>本请求最后参与 {{mode===1?6:7}}　·　延迟保护{{mode?'开':'关'}}</div>
<div class="controls note"><button v-for="k in [6,7,8]" :key="k" :aria-pressed="t===k" @click="t=k">处理至 {{k}}</button></div>
<div aria-live="polite">
<div class="rack"><span v-for="k in [6,7,8]" :key="k" class="cell" :class="k<=t?'active':'past'">{{k}} {{k<=t?'已处理':'待处理'}}</span></div>
<div class="hint" :class="released?'label':'extra'">{{!queued?'直接调用管理器 free':released?'达到 8，块池接收 41、40':'页 40、41 仍在等待序号 8'}}</div>
</div>
<figcaption>调用实际调度器方法得到的三组边界。用替身记录块池调用，没有发起远程传输。这里只计有输入行的步骤。</figcaption>
</figure>
</template>
