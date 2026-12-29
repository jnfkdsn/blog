<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const c=ref(2),reuse=ref(true),plain=ref(false)
const plans=computed(()=>['rrr','prr','prp','ppr','ppp'].filter(s=>!plain.value||s[1]==='r').map(s=>{
  const count=s[0]==='r'?0:Number(s[1]==='r')+Number(s[2]==='r')
  const n=reuse.value?Math.min(1,count):count
  const run=(s[0]==='r'?6:3)+(s[1]==='r'?2:5)+(s[2]==='r'?2:4)
  return {s,n,run,cost:run+n*c.value}
}))
const best=computed(()=>Math.min(...plans.value.map(x=>x.cost)))
</script>

<template>
  <Panel title="按使用边计价，还是给普通副本付一次钱">
    <label>每次转换 {{c}} <input type="range" min="0" max="6" v-model.number="c" aria-label="转换代价"></label>
    <div class="switches">
      <button :aria-pressed="reuse" @click="reuse=!reuse">{{reuse?'共用普通副本':'逐边转换'}}</button>
      <button :aria-pressed="plain" @click="plain=!plain">{{plain?'P 只接受 r':'P 两种都接受'}}</button>
    </div>
    <div v-for="p in plans" :key="p.s" class="row">
      <b class="mono">{{p.s}}{{p.cost===best?' ✓':''}}</b>
      <div>{{p.run}} + {{p.n}} × {{c}} = {{p.cost}}
        <div class="track"><i :style="{width:p.cost/21*100+'%'}" :class="{first:p.cost===best}"/></div>
      </div>
    </div>
    <div class="note" aria-live="polite">最低 {{best}}。{{plans.filter(p=>p.cost===best).map(p=>p.s).join('、')}} 达到这个成本。可在代价 2 时切换是否共用。</div>
  </Panel>
</template>
