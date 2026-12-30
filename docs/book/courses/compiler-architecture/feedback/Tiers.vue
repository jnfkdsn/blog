<script setup>
import { ref,computed } from 'vue'
import Diagram from '../planning/Diagram.vue'
const rounds=ref(60), ready=ref(true)
const options=computed(()=>[
 ['解释',0,8*rounds.value],['基线',ready.value?0:120,5*rounds.value],['专用',300,rounds.value]
].map(([name,c,t])=>({name,c,t,total:c+t})))
const scale=computed(()=>Math.max(...options.value.map(a=>a.total)))
const winners=computed(()=>options.value.filter(x=>x.total===Math.min(...options.value.map(a=>a.total))).map(x=>x.name))
</script>
<template>
  <Diagram title="从现在开始，还要等多久">
    <div class="switches">
      <button v-for="r in [false,true]" :key="String(r)" :aria-pressed="ready===r" @click="ready=r">{{r?'已有基线代码':'尚未编译'}}</button>
    </div>
    <label>剩余 {{rounds}} 轮 <input type="range" min="1" max="130" v-model.number="rounds"></label>
    <div class="sub">灰色为还要支付的编译时间，主题色为执行时间。假定始终符合专用条件，转换免费。</div>
    <div class="row" v-for="x in options" :key="x.name">
      <strong>{{x.name}}</strong><div>{{x.c}} + {{x.t}} = {{x.total}}
        <div class="track" style="display:flex"><i :style="{width:x.c/scale*100+'%'}"></i><i class="first" :style="{width:x.t/scale*100+'%'}"></i></div>
      </div>
    </div>
    <div class="note" aria-live="polite">{{winners.join('与')}}{{winners.length>1?'并列最短':'耗时最短'}}。{{ready?'已花过的 120 对三种选择都一样。':'两种编译费用都还没有付。'}}</div>
  </Diagram>
</template>
