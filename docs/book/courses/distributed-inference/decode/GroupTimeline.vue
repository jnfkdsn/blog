<script setup>
import "./decode.css"
import { ref, computed } from "vue"
import one from "../../../../../examples/distributed-inference/decode/results/qwen.json"
import two from "../../../../../examples/distributed-inference/decode/results/striped.json"
const changed=ref(false),j=ref(2),repair=ref(false)
const record=computed(()=>changed.value?two:one)
const now=computed(()=>record.value.messages[j.value])
const seq=computed(()=>repair.value?now.value.repair_seq:now.value.seq)
</script>
<template>
  <figure class="di" data-demo="GroupTimeline">
<div class="choose"><button v-for="(s,i) in ['相邻编组','交错编组']" :key="s" :aria-pressed="changed===!!i" @click="changed=!!i">{{s}}</button></div>
<div class="choose"><button v-for="k in [0,1,2,3,4,5]" :key="k" :aria-pressed="j===k" @click="j=k">{{Math.floor(k/2)}} 轮{{k%2?'乙':'甲'}}</button></div>
<div class="choose"><button v-for="(s,i) in ['正常运行','第 2 轮前补算']" :key="s" :aria-pressed="repair===!!i" @click="repair=!!i">{{s}}</button></div>
<div class="pair"><div v-for="(a,i) in seq" :key="i"><strong>组 {{record.ranks[i].join('、')}}</strong><br>[{{a[0]}}, {{a[1]}})<br>共 {{a[1]-a[0]}} 次</div></div>
<div v-for="(r,k) in now.rows" :key="r" class="tally"><b>{{r}}</b><span>残差 {{record.ranks[0][k]}} → {{record.ranks[1][k]}}</span><span>选出 {{now.selected[k]}}</span></div>
<div class="readout" aria-live="polite">微批 {{j}}，两组起点相差 {{Math.abs(seq[1][0]-seq[0][0])}} 次。输入 {{now.inputs.join('、')}}。按表头中的轮次、批号与请求位置配对。</div>
<figcaption>切换编组只改变同伴。补算使第 2 轮两组的起点分别增加 57、56。选词显示正常路径的编号，区间含左端、不含右端。</figcaption>
  </figure>
</template>
