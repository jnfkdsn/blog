<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const ld=ref(16),h=ref(0)
const users=computed(()=>Array.from({length:32},(_,b)=>Array.from({length:16},(_,i)=>i).filter(i=>(i*ld.value+h.value)%32===b)))
const used=computed(()=>users.value.filter(a=>a.length))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">一次权重读取落到哪些 bank <span class="label">j = 0 · FP32</span></div>
<div class="options"><button v-for="n in [16,17,18,24,32]" @click="ld=n" :aria-pressed="ld===n">行距 {{n}}</button></div>
<label class="line">片内列 h = {{h}} <input type="range" min="0" max="15" v-model.number="h"></label>
<div class="banks"><div v-for="(list,i) in users" :class="{full:list.length>1,once:list.length===1}"><b>{{i}}</b><span>{{list.length||'·'}}</span></div></div>
<div class="answer" aria-live="polite">共用到 {{used.length}} 个 bank。每个被访问的 bank 最多提供 {{Math.max(...used.map(a=>a.length))}} 个不同的字。bank {{h}} 服务的横坐标为 {{users[h].join('、')}}。</div>
</div><figcaption>上面的小字是 bank 编号，下面是不同地址的数量。第二个半束复用同一批地址，已计入广播。图中只画一次标量读取，未模拟编译后的向量指令。</figcaption></figure>
</template>
<style scoped>
.banks{display:grid;grid-template-columns:repeat(8,1fr);gap:4px;margin:14px 0}
.banks div{display:grid;text-align:center;border-radius:4px;background:var(--vp-c-bg-soft);line-height:1.4;padding:4px 0;color:var(--hint)}
.banks b{font-size:11px;font-weight:400}
.banks .once{background:var(--tile);color:var(--ac)}.banks .full{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1)}
.banks span{font-size:15px;font-weight:650}
</style>
