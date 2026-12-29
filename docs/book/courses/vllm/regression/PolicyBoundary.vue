<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const choices=[32,33,42,43,64,65,85,86,129]
const n=ref(33)
const p=computed(()=>[32,64,128,192].find(x=>x>=n.value))
const change=computed(()=>2*p.value>3*n.value && n.value>=33)
</script>

<template>
<figure class="ve vc gen rgx" data-demo="PolicyBoundary">
<div class="controls"><button v-for="m in choices" :key="m" @click="n=m" :aria-pressed="m===n">{{m}} 行</button></div>
<div class="tape"><strong>原策略</strong>分段重放 {{p}} 行，填充 {{p-n}} 行</div>
<div class="run"><span>真实行</span><div><i :style="{width:(100*n/192)+'%'}"></i></div><b>{{n}}</b></div>
<div class="run"><span>捕获规格</span><div><i class="hot" :style="{width:(100*p/192)+'%'}"></i></div><b>{{p}}</b></div>
<div class="run"><span>修改后</span><div><i class="cool" :style="{width:(100*(change?n:p)/192)+'%'}"></i></div><b>{{change?n:p}}</b></div>
<div class="readout" aria-live="polite">两倍规格 {{2*p}} {{change?'大于':'不大于'}} 三倍输入 {{3*n}}。{{change?'改走 '+n+' 行无图调用。':'保留 '+p+' 行分段重放。'}}</div>
<figcaption>其余条件固定为普通预填充。42 和 43 行在同一捕获区间内，策略却作出相反选择。</figcaption>
</figure>
</template>
