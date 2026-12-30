<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const g=ref(1), j=ref(2)
const heads = Array.from({length:32}, (_,i)=> ['Q'+(i>>1),'Q'+(2*Math.floor(i/4)+1),'K'+(i>>2),'V'+(i>>2)][i%4])
const row=computed(()=>g.value*4+j.value)
const dst=computed(()=>[g.value*2,g.value*2+1,16+g.value,24+g.value][j.value])
</script>

<template>
<figure class="ve vc gen ext" data-demo="HeadRows">
<div class="controls">
<button v-for="i in 8" :key="i" :aria-pressed="g===i-1" @click="g=i-1">组 {{i-1}}</button>
</div>
<b>选择组内的头</b>
<div class="coords"><button v-for="i in 4" :key="i" :aria-pressed="j===i-1" @click="j=i-1">{{heads[g*4+i-1]}}</button></div>
原文件 · 每格 128 行
<div class="coords tiny" style="--columns:8"><span v-for="(h,i) in heads" :key="h" :class="{on:row===i,off:dst===i && row!==i}">{{h}}</span></div>
融合投影 · 先排 Q，再排 K、V
<div class="coords tiny" style="--columns:8"><span v-for="i in 32" :key="i" :class="{live:i===dst+1}">{{i<17?'Q'+(i-1):i<25?'K'+(i-17):'V'+(i-25)}}</span></div>
<div class="detail" aria-live="polite"><b>{{heads[row]}} 的起始行 {{row*128}} → {{dst*128}}</b><br>{{row===dst?'这个头恰好原位保留。':'直接展平会在目标位置读到 '+heads[dst]+'。'}}</div>
<figcaption>序号和行号均从 0 起算。虚线框标出文件里原先占据目标行的头。</figcaption>
</figure>
</template>
