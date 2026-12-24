<script setup>
import {ref} from 'vue'
import '../recovery/trace.css'
import trace from '../../../../../examples/inference-systems/results/inflight/evidence.txt?raw'
const titles=['三行分数','检查 KV','追加编号 5']
const seen=ref([])
const cases=trace.trim().split(/(?=^case )/m).filter(Boolean).map(block=>{
  const [first,raw,kv,next]=block.trim().split('\n')
  const v=raw.match(/row \[(.*)\] log p\(2\|4\) (.*)/)
  return [first.slice(-6),v[1].replace("'nonfinite'",'非有限值')+'，目标对数概率 '+v[2],
    kv.endsWith('[]')?'相同':'B 第 0 层 V 有差异',next.split(' ').pop()]
})
function choose(i){seen.value=seen.value.includes(i)?seen.value.filter(v=>v!==i):[...seen.value,i]}
</script>
<template>
<figure class="restore-fig">
  <strong>四次执行都返回了同样的两个编号</strong>
  <div class="opts">
    <button v-for="(title,i) in titles" :key="i" :aria-pressed="seen.includes(i)" @click="choose(i)">{{title}}</button>
  </div>
  <div aria-live="polite">
    <div v-for="(r,i) in cases" :key="i" class="note">
      <b>记录 {{i}}　末行编号 {{r[0]}}</b>
      <div v-if="seen.includes(0)">逐行最大差 {{r[1]}}</div>
      <div v-if="seen.includes(1)">缓存 {{r[2]}}</div>
      <div v-if="seen.includes(2)">下一步分数最大差 {{r[3]}}</div>
    </div>
  </div>
  <figcaption>逐行最大差与后继差均取词表分数的最大绝对差。数值按读者工程输出舍入。再次点击可隐藏一项观察。</figcaption>
</figure>
</template>
