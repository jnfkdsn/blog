<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const a=ref(1),p=ref(49)
const counts=computed(()=>[65,193].map(n=>Math.ceil(n/p.value)))
const tasks=computed(()=>counts.value[0]+counts.value[1])
const offsets=computed(()=>{
 const ptr=[0]
 for(let i=0;i<4;i++)ptr.push(ptr[i]+counts.value[i<a.value?0:1])
 return ptr
})
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">六项预算能否容纳这一批<span class="label">65 页 + 193 页</span></div>
<div class="options"><button v-for="n in [1,3]" @click="a=n" :aria-pressed="a===n">{{n}} + {{4-n}} 行</button></div>
<label class="line">上限 {{p}} 页 <input type="range" min="8" max="193" v-model.number="p"></label>
<div class="options"><button v-for="n in [16,48,49,97]" @click="p=n" :aria-pressed="p===n">{{n}} 页</button></div>
<div v-for="(n,i) of counts"><div class="line"><b>{{i?'B':'A'}}　{{i?4-a:a}} 行</b><span>{{n}} 项</span></div>
<div class="tasks"><i v-for="k in n" :style="{flex:Math.min(p,(i?193:65)-(k-1)*p)}"></i></div></div>
<div class="metrics"><span>工作项<b>{{tasks}}</b></span><span>展开为主块<b>{{8*tasks}}</b></span><span>每头局部结果<b>{{offsets[4]}}</b></span></div>
<div class="answer" aria-live="polite">逻辑合并边界 [{{offsets.join(', ')}}]。{{tasks>6?'超过当前图模式预留容量。':tasks===2?'每条只需一段，普通执行可以直接写结果。':'任务容量足够，仍需核对行表和段号。'}}</div>
</div><figcaption>每段的条宽按本请求的页数占比绘制。任务数按有效项计，未计入图模式为凑够固定网格而保留的空位。</figcaption></figure>
</template>
<style scoped>.tasks{display:flex;gap:2px;height:13px}.tasks i{background:var(--ac);border-radius:3px}.tasks i:last-child{background:var(--amber)}</style>
