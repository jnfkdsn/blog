<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const i=ref(0)
const cases=[
 {armed:'分支处留存',key:768,b:768,bl:159,c:768,note:'组 1 在 768 缺失，B 仍从零开始。补存后 C 拿到 12、18、14。'},
 {armed:'默认关闭',key:768,b:576,bl:351,c:576,note:'已看见 768，但只在整页处停止。C 在 768 处仍缺组 1。'},
 {armed:'首条改长',key:576,b:576,bl:351,c:576,note:'第一条长提示只登记了 576 和 896。后一处已经分叉，查找只能看见 576。'}
]
const x=computed(()=>cases[i.value])
</script>

<template>
<figure class="ve hy" data-demo="Junction">
<div class="controls"><button v-for="(item,j) in cases" :key="j" @click="i=j" :aria-pressed="j===i">{{item.armed}}</button></div>
<div aria-live="polite">
<div class="hy-row"><strong>实际共享 768</strong><span>索引可见 {{x.key}}</span></div>
<div class="hy-row"><strong>B · 仍需 927 行</strong><span>{{x.b}} + {{x.bl}}</span></div>
<div class="hy-band"><span :style="{flex:x.b}"/><span class="hy-warm" :style="{flex:x.bl}"/></div>
<div class="hy-row"><strong>C · 命中 {{x.c}}</strong><span class="hy-value">还需 {{771-x.c}} 行</span></div>
<div class="hy-band"><span class="hy-teal" :style="{flex:x.c}"/><span class="hy-warm" :style="{flex:771-x.c,minWidth:'3px'}"/></div>
<div class="hy-note">{{x.note}}</div>
</div>
<figcaption>上条按 B 的两次前向分段。下条绿色为 C 跳过的行，橙色为 C 仍需处理的提示。其中最后三行始终是新输入。两条按各自的提示长度归一化。第三种保持开关开启，不主动驱逐。</figcaption>
</figure>
</template>
