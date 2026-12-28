<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import tree from '../../../../../examples/inference-optimization/results/inflight/tree.json'
const mode=ref(2)
const t=tree.data
const trace=computed(()=>mode.value===3?t.stop:t.tests[mode.value].trace)
const draws=computed(()=>t.tests[Math.min(2,mode.value)].draws)
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">一次重放，四种抽样与停止结果</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['根后离树','命中左孩子','走到右子树叶子','在 6554 终止']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div v-for="(i,j) in trace.keep" class="meter" :key="i">
     <div class="readout"><b>行 {{i}} · 输入 {{t.nodes[i]}}</b><span>u = {{draws[j]}}</span></div>
     <div class="stepbar"><span v-for="v in t.law[i].tokens" :key="v" :class="{yes:v===trace.output[j]}">{{v}}</span></div>
     <div class="note">分界 {{t.law[i].cuts.map(x=>x.toFixed(5)).join(' 和 ')}}</div>
    </div><div class="result" aria-live="polite">保留行 {{trace.keep.join('、')}} · 输出 {{trace.output.join('、')}}<br>{{trace.terminal?'到此结束，不再追加输入。':'下次送入 '+trace.output[trace.output.length-1]}}</div>
  </div>
  <figcaption>每个节点依次列出前三名，突出本次选中的词元。最后两组使用相同的随机数，停止条件改变了实际消耗的个数。</figcaption>
</figure>
</template>
