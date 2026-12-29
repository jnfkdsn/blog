<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const runs=[
 ['224 页',[[180,77,'第一次分块'],[189,64,'继续预填充'],[189,53,'继续预填充']], '已在生成'],
 ['160 页',[[0,25,'未准入'],[0,24,'仍在等待'],[0,24,'仍在等待']], '首次准入'],
 ['160 页分块准入',[[180,13,'第一次分块'],[189,0,'累计处理 369 行'],[0,24,'被抢占并归还 24 页']], '重新准入']]
const m=ref(1), batch=ref(0)
const v=computed(()=>runs[m.value][1][batch.value])
</script>

<template>
<figure class="ve vc gen rgx" data-demo="AdmissionWindows">
<div class="controls"><button v-for="([s],i) in runs" :key="s" :aria-pressed="i===m" @click="m=i">{{s}}</button></div>
<div class="controls"><button v-for="i in [0,1,2]" :key="i" :aria-pressed="i===batch" @click="batch=i">批次 {{11+i}}</button></div>
<div class="run"><span>请求 3</span><div><i :style="{width:v[0]*100/192+'%'}"></i></div><b>{{v[0]}} 行</b></div>
<div class="run"><span>空闲页</span><div><i class="cool" :style="{width:v[1]/80*100+'%'}"></i></div><b>{{v[1]}} 页</b></div>
<div aria-live="polite" class="readout">请求 3 {{v[2]}}。到批次 52，{{runs[m][2]}}。</div>
<figcaption>上条是请求 3 本轮拿到的行数，下条是整座页池的剩余可分配页数。批次从 0 开始，前两种设置都检查整段输入能否容纳。</figcaption>
</figure>
</template>
