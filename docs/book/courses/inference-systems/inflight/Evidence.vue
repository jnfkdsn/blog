<script setup>
import {ref} from 'vue'
import '../recovery/trace.css'
import trace from '../../../../../examples/inference-systems/results/inflight/evidence.txt?raw'
const titles=['三行分数','检查 KV','追加编号 5']
const seen=ref([])
const cases=trace.trim().split(/(?=^case )/m).filter(Boolean).map(block=>{
  const [first,raw,kv,next]=block.trim().split('\n')
  const v=raw.match(/row \[(.*)\] log p\(2\|4\) (.*)/)
  const cache=kv.match(/'V', ([^\]]+)\]/)
  const follow=next.trim().split(/\s+/)
  return [first.slice(-6),v[1].replace("'nonfinite'",'非有限值')+'，目标对数概率 '+v[2],
    cache?'B 第 0 层 V 最大差 '+cache[1]:'各层均在容差内',
    follow[3]+(follow.at(-1)==='True'?'，在容差内':'，超过容差')]
})
function choose(i){seen.value=seen.value.includes(i)?seen.value.filter(v=>v!==i):[...seen.value,i]}
</script>
<template>
<figure class="restore-fig">
  <strong>五次执行都返回了同样的两个编号</strong>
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
  <figcaption>逐行最大差与后继差均取词表分数的最大绝对差。先按绝对容差 10⁻¹² 验收，图中数值再舍入。再次点击可隐藏一项观察。</figcaption>
</figure>
</template>
