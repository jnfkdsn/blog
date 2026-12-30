<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const limit=ref(150)
const runs=[
 {name:'固定行布局', plans:[['000',55.481707,110019.4],['100',126.223024,116280.8],['001',177.221421,111697.8]]},
 {name:'保留两种布局',plans:[['000',55.481707,110019.4],['011',101.407269,112649.4],['110',158.870016,107802.6]]}
]
function pick(plans){
 let best
 for(const p of plans)if(p[1]<=limit.value&&(!best||best[2]>p[2]))best=p
 return best?best[0]:'无'
}
</script>
<template>
 <Diagram title="column 图的候选何时能交付">
  <label>预算 {{limit}} ms<input type="range" v-model.number="limit" min="40" max="190"></label>
  <div v-for="r in runs" :key="r.name">
   <div>{{r.name}}　选中 <strong>{{pick(r.plans)}}</strong></div>
   <div class="boxes" style="--cols:3">
    <div class="node" v-for="[id,t] in r.plans" :key="id" :class="{now:t<=limit,faint:t>limit}">{{id}}<span class="sub">{{t.toFixed(2)}} ms</span></div>
   </div>
  </div>
  <div class="note" aria-live="polite">{{limit<56?'还没有任何候选准备完。':limit<159?'两边在截止时都交付 000。':'保留布局的一方已经试完 110，按试跑选择它。'}}</div>
 </Diagram>
</template>
