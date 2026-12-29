<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const group=ref('HP')
const ret=ref('R')
const args={H:'',P:'H',Q:'H',R:'PQ'}
const result=computed(()=>{
  const input=new Set(),output=new Set()
  for(const [node,vs] of Object.entries(args)){
    const inside=group.value.includes(node)
    if(inside && ret.value.includes(node)) output.add(node)
    for(const v of vs) {
      if(inside && !group.value.includes(v)) input.add(v)
      if(!inside && group.value.includes(v)) output.add(v)
    }
  }
  return [input,output].map(s=>[...s].sort().join('、')||'无')
})
</script>

<template>
  <Panel title="选出一组计算，沿边界收集它需要的值">
    <div class="rail">区域
      <button v-for="s in ['HP','PR','HPQ','HPR','HPQR']" :key="s" @click="group=s" :aria-pressed="group===s">{{s}}</button>
    </div>
    <div class="rail">交付
      <button v-for="s in ['R','RP','RH']" :key="s" @click="ret=s" :aria-pressed="ret===s">{{s.split('').join('、')}}</button>
    </div>
    <div class="center">
      <span class="node" :class="{now:group.includes('H')}">H</span>
      <div>↙　　　　↘</div>
      <div class="boxes"><div class="node" v-for="s in ['P','Q']" :key="s" :class="{now:group.includes(s)}">{{s}}</div></div>
      <div>↘　　　　↙</div>
      <span class="node" :class="{now:group.includes('R')}">R</span>
    </div>
    <div class="boxes" aria-live="polite">
      <div class="node">读入<br><b>{{result[0]}}</b></div>
      <div class="node">交出<br><b>{{result[1]}}</b></div>
    </div>
    <div class="sub">仅列四个节点之间和返回处的值。{{group==='HPR'?'注意 Q 同时处在一次离开和一次进入的路径上。':'选中的节点以底色标出。'}}</div>
  </Panel>
</template>
<style scoped>
span.node{display:inline-block;min-width:50px}.center{margin:16px auto;max-width:230px}.center .boxes{margin:0}
</style>
