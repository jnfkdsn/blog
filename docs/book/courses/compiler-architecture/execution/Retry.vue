<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const first=ref(1)
const second=ref(1)
const history=computed(()=>first.value+second.value)
const desc=computed(()=>['少了一次通知。','通知历史与一次成功一致。','多了一次通知。'][history.value])
</script>

<template>
  <Panel title="拼接两次尝试，检查同一次通知">
    <div class="sub">只比较通知。假定所有计算可以重做，结果已隔离，第二次成功。通知内容总为 4。</div>
    <div class="row"><b>失败时</b><div class="switches"><button v-for="(n,i) in ['尚未通知','已经通知']" :key="n" :aria-pressed="first===i" @click="first=i">{{n}}</button></div></div>
    <div class="row"><b>再执行</b><div class="switches"><button v-for="(n,i) in ['跳过通知','照常通知']" :key="n" :aria-pressed="second===i" @click="second=i">{{n}}</button></div></div>
    <div class="boxes"><div class="node">一次成功<br>4</div><div class="node" :class="{alert:history!==1,now:history===1}">拼接后<br>{{history===0?'∅':history===1?'4':'4 → 4'}}</div></div>
    <div class="note" aria-live="polite">{{desc}}如果故障报告无法区分是否已通知，试试保持第二次策略不变，只切换第一行。</div>
  </Panel>
</template>
