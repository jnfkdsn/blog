<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const rows=[
 {name:'A',tokens:['2','3'],ok:2,out:'234',id:'1234'},
 {name:'B',tokens:['2','8'],ok:1,out:'23',id:'123'},
 {name:'C',tokens:['9','3'],ok:0,out:'2',id:'12'}]
const pick=ref(1),sync=ref(false)
const r=computed(()=>rows[pick.value])
const count=computed(()=>sync.value&&pick.value===2?2:3)
</script>

<template>
<figure class="ve vc gen" data-demo="TrialPath">
<div class="controls"><button v-for="(x,i) in rows" :key="i" :aria-pressed="pick===i" @click="pick=i">{{x.name}} · 草稿 {{x.tokens.join('')}}</button></div>
<div class="controls"><button :aria-pressed="!sync" @click="sync=false">异步</button><button :aria-pressed="sync" @click="sync=true">同步</button></div>
<div aria-live="polite">
<div class="trace"><b>前缀 1</b>本轮 {{count}} 行预测</div>
<div class="flow">
<div v-for="j in count" :key="j" :class="['lane',j<=r.ok?'safe':j===r.ok+1?'warn':'']">
 <b>行 {{j-1}}</b>　
 <template v-if="j<=r.ok+1">允许 {{j+1}}　{{j<=r.ok?'试读 '+r.tokens[j-1]+' 成功':j===3?'额外预测':'试读 '+r.tokens[j-1]+' 失败'}}</template>
 <template v-else>不会到达 · 掩码全开</template>
</div></div>
<div class="box">回退 {{r.ok}} 项 → 恢复前缀 1<br/>确认后追加 {{r.out}} → 新前缀 {{r.id}}</div>
</div>
<figcaption>三条请求采用相同正则。切换到 C，比较两种调度方式实际提交的行数。</figcaption>
</figure>
</template>
