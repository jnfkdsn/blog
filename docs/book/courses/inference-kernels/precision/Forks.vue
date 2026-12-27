<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[0,0.4033912,0.3615975,0.3588684,0.4328779,0.1187077],[4,0.3123603,0.1836271,0.2316598,0.2544285,0.1594316],[3,0.379343,0.129065,0.0766017,0.3487114,0.5353641],[2,0.395572,0.1674957,0.2678457,0.2851202,0.2189801]]
const choice=ref(0)
const labels=['编译器','蔬菜汤','天空','Python']
const candidates=[[" a"," the"],[".",","],["由","在"],[" if"," #"]]
const row=computed(()=>data[choice.value])
</script>
<template>
<figure class="ker pr-forks">
 <div class="panel">
  <div class="top">贪心续写第一次选择不同词元时的概率<span class="label">共同前缀上重新前向</span></div>
  <div class="options"><button v-for="(label,j) in labels" :key="j" @click="choice=j" :aria-pressed="choice===j">{{label}}</button></div>
  <div class="note">候选 A「{{candidates[choice][0]}}」　候选 B「{{candidates[choice][1]}}」</div>
  <div v-for="(k,i) in ['FP16','W4A16']" :key="k">
   <div class="line"><b>{{k}}</b><span>第 {{row[0]+1}} 次选择</span></div>
   <div class="bars"><span v-for="j in [1,2]" :key="j" :style="{width:100*row[2*i+j]+'%'}"/></div>
   <div class="line"><span>A　{{(row[2*i+1]*100).toFixed(2)}}%</span><span>B　{{(row[2*i+2]*100).toFixed(2)}}%</span></div>
  </div>
  <div class="answer" aria-live="polite">原模型中 A 比 B 高 {{((row[1]-row[2])*100).toFixed(2)}} 个百分点，替换后 B 领先 {{((row[4]-row[3])*100).toFixed(2)}} 个百分点。全词表总变差 {{row[5].toFixed(4)}}。</div>
 </div>
 <figcaption>每行左段为原模型首选 A，暖色为四位模型首选 B。其余词元合并为灰底。A 和 B 不一定是原模型的前两名。</figcaption>
</figure>
</template>
<style scoped>
.bars{display:flex;background:var(--vp-c-bg-soft);height:16px;border-radius:5px;overflow:hidden}.bars span:first-child{background:var(--ac)}.bars span+span{background:var(--amber)}
</style>
