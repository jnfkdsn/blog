<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const k=ref(2)
const h=[1,3,2,1], w=[[1,2,3,0],[3,1,0,1],[2,-1,1,3],[0,2,1,1]]
const acc=computed(()=>w.slice(0,k.value).reduce((a,row,t)=>a.map((v,i)=>v+h[t]*row[i]),[0,0,0,0]))
</script>

<template>
  <Panel title="每个通道沿着自己的列累加">
    <div class="rail">当前 k
      <button v-for="i in [0,1,2,3]" :key="i" :aria-pressed="k===i" @click="k=i">{{i}}</button>
    </div>
    <div class="sub">H 的这一行是 [1, 3, 2, 1]。当前从中取出 {{h[k]}}。</div>
    <div class="boxes" style="--cols:4" aria-live="polite">
      <div v-for="(v,j) in acc" :key="j" class="node">
        <b>列 {{j}}</b>
        <div>{{v}}</div>
        <div class="mark">+ {{h[k]}} ×<br>{{w[k][j]}}</div>
        <strong>= {{v+h[k]*w[k][j]}}</strong>
      </div>
    </div>
    <div class="note">每列上面是原部分和，底部是本步结束时的新值。四个通道之间不相加。</div>
  </Panel>
</template>
