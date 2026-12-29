<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const both=ref(true)
const pc=ref(3)
const code=computed(()=>['alloc c','dot a w c','alloc y','post c b y',both.value?'return c y':'free c',...(both.value?[]:['return y'])])
const before=computed(()=>both.value?['A W B','A W B','C B','C B','C Y','∅']:['A W B','A W B','C B','C B','Y','Y','∅'])
const read=computed(()=>pc.value===1?'A W':pc.value===3?'C B':pc.value===code.value.length-1?(both.value?'C Y':'Y'):'∅')
</script>

<template>
  <Panel title="从返回处反推每一步之前的需求">
    <div class="switches"><button v-for="(n,i) in ['返回 C、Y','只返回 Y']" :key="n" :aria-pressed="both===!i" @click="both=!i;pc=Math.min(pc,4)">{{n}}</button></div>
    <div class="switches"><button v-for="(op,i) in code" :key="op" :aria-pressed="pc===i" @click="pc=i">{{i}} {{op}}</button></div>
    <div class="row"><span>执行以后</span><b>{{before[pc+1]}}</b></div>
    <div class="row"><span>本步定义</span><span>去掉　{{pc===1?'C':pc===3?'Y':'∅'}}</span></div>
    <div class="row"><span>本步读取</span><span>并入　{{read}}</span></div>
    <div class="row mark"><span>执行以前</span><b>{{before[pc]}}</b></div>
    <div class="note" aria-live="polite">{{pc===3?(both?'完成 post 后还需要 C，不能直接覆盖。':'C 只需保存到 post 读完。'):'这里只追踪逻辑值。占用的空间和需要归还的权限另记。'}}</div>
  </Panel>
</template>
