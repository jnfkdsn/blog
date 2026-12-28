<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const n=ref(7)
const ranges=[[2,4,8],[6,8,12]]
const valid=computed(()=>ranges.map(([l,_,h],i)=>n.value>=l&&n.value<=h?i:null).filter(v=>v!==null))
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">同一行数在哪些优化配置内？</div>
    <div class="controls"><button v-for="v in [1,4,7,9,12,13]" :key="v" :aria-pressed="n===v" @click="n=v">{{v}} 行</button></div>
    <div v-for="([lo,opt,hi],i) in ranges" :key="i" class="meter">
      <div class="readout"><b>配置 {{i}}</b><span>调优点 {{opt}} 行</span></div>
      <div class="ticks"><span v-for="k in 13" :key="k" :class="{yes:k>=lo&&k<=hi,focus:k===n,opt:k===opt}">{{k}}</span></div>
    </div>
    <div class="result" aria-live="polite">{{valid.length?'可选配置 '+valid.join(' 和 ')+'，输出形状 ['+n+', 1024]。':'两套配置都不覆盖，不能直接提交。'}}</div>
  </div>
  <figcaption>底色显示范围，边框标出当前输入，短横线标出 OPT。图按范围推导，实机测试的点见下文。</figcaption>
</figure>
</template>
