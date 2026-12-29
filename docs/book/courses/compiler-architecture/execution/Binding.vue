<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const packed=ref(true)
const order=ref(false)
const data=computed(()=>packed.value?[2,1,1,0,5,-2]:[2,0,1,5,1,-2])
const ix=(k,j)=>order.value?3*j+k:2*k+j
const col=ref(0)
const terms=computed(()=>[1,-2,3].map((a,k)=>a*data.value[ix(k,col.value)]))
</script>

<template>
  <Panel title="长度相同的权重，两种解释">
    <div class="switches"><button v-for="(n,i) in ['传 W','传 Wᵀ']" :key="n" :aria-pressed="packed===!!i" @click="packed=!!i">{{n}}</button>
    <button v-for="(n,i) in ['读 2k+j','读 3j+k']" :key="n" :aria-pressed="order===!!i" @click="order=!!i">{{n}}</button></div>
    <div class="boxes" style="--cols:6"><div class="node" v-for="(x,i) in data" :key="i" :class="{now:[0,1,2].some(k=>ix(k,col)===i)}"><span class="sub">{{i}}</span>{{x}}</div></div>
    <div class="switches"><button v-for="i in [0,1]" :key="i" :aria-pressed="col===i" @click="col=i">C[0, {{i}}]</button></div>
    <div class="row" v-for="(t,k) in terms" :key="k"><span>k = {{k}}</span><span>{{ [1,-2,3][k] }} × {{ data[ix(k,col)] }} = {{t}}　<span class="sub">权重下标 {{ix(k,col)}}</span></span></div>
    <div class="note" aria-live="polite">合计 {{terms.reduce((a,b)=>a+b,0)}}，预期 {{[3,-16][col]}}。{{packed===order?'排列与寻址相符。':'入口检查长度时发现不了这次错配。'}}实际 pair_v1 固定使用 2k+j。</div>
  </Panel>
</template>
