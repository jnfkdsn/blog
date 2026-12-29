<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const i=ref(0)
const row=computed(()=>[
 {start:0,end:769,p:768,info:'A · 内部导出',msg:'偏移 768，写入块 6、7、8。工作状态继续处理最后一行。'},
 {start:768,end:927,p:896,info:'B · 第二段',msg:'偏移 128，目标块为 20、21、22。这里已经处理过前 768 项。'},
 {start:576,end:927,p:896,info:'B · 较早切分',msg:'偏移 320，仍然保存长度 896 的状态，和上个选项的目标位置相同。'}
][i.value])
</script>

<template>
<figure class="ve hy" data-demo="Checkpoint">
<div class="controls"><button v-for="(tag,j) in ['A 一次执行','B 从 768','B 从 576']" :key="j" :aria-pressed="j===i" @click="i=j">{{tag}}</button></div>
<div aria-live="polite">
<div class="hy-row"><strong>{{row.info}}</strong><span>处理 [{{row.start}}, {{row.end}})</span></div>
<div class="hy-band"><span v-if="row.start" class="hy-empty" :style="{flex:row.start}"/><span class="hy-teal" :style="{flex:row.p-row.start}"/><span :style="{flex:row.end-row.p,minWidth:'3px'}"/></div>
<div class="hy-path"><div class="hy-read">导出长度<br/><strong>{{row.p}}</strong></div>→<div class="hy-write">工作状态长度<br/><strong>{{row.end}}</strong></div></div>
<div class="hy-row"><strong>存入窗口的三个位置</strong><span>{{row.p-3}}、{{row.p-2}}、{{row.p-1}}</span></div>
<div class="hy-note">{{row.msg}}</div>
</div>
<figcaption>斜纹是先前处理的行。绿色部分从这一段的起点到快照边界，蓝色是之后的计算，极短段略作放大。B 的两次执行取自下文分支对照。</figcaption>
</figure>
</template>
