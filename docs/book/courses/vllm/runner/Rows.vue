<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const r=ref(1)
const b=computed(()=>r.value===0?['A',0,3,18,16,19]:r.value<10?['B',1,2,46,546,55]:['C',10,1,0,700,9])
const j=computed(()=>r.value-b.value[1])
</script>

<template>
<figure class="ve" data-demo="Rows">
<div class="controls"><button v-for="x in [0,1,9,10,18]" :key="x" @click="r=x" :aria-pressed="r===x">行 {{x}}</button></div>
<input aria-label="展平输入行" type="range" v-model.number="r" min="0" max="18"/>
<div class="strip" aria-hidden="true"><span v-for="x in 19" :key="x" style="flex:1" :class="x-1===r?'accent':x===1||x>10?'solid':'history'" :style="{opacity:x-1===r?1:0.38}"></span></div>
<div class="subtitle"><span>A · 1 行</span><span>B · 9 行</span><span>C · 9 行</span></div>
<div aria-live="polite">
<div class="box">输入行 {{r}} 属于 <b class="focus">{{b[0]}}</b>，状态槽 {{b[2]}}。段内偏移 {{r}} − {{b[1]}} = {{j}}。</div>
<div class="pair space"><div class="box">输入编号 <b>{{b[4]+j}}</b><br/>逻辑位置 {{b[3]+j}}</div><div class="box">本行可见 <b class="label">{{b[3]+j+1}}</b> 项<br/>段末总长 {{b[5]}}</div></div>
<div class="strip"><span class="history" :style="{flex:b[3]+j+1}"></span><span v-if="b[5]>b[3]+j+1" class="dash" :style="{flex:b[5]-b[3]-j-1}"></span></div>
</div><figcaption>上方橙色标记选中的输入行。下方只看所属请求，斜纹是已经在本批算出、对该行仍不可见的未来位置。</figcaption>
</figure>
</template>
