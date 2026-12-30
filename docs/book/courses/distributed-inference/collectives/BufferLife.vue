<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const inplace=ref(false),point=ref(1)
const bad=computed(()=>point.value<(inplace.value?2:1))
</script>
<template>
  <figure class="di" data-demo="BufferLife">
<div class="choose"><button v-for="(v,i) in ['分开存放','原地归约']" :key="v" :aria-pressed="inplace===!!i" @click="inplace=!!i">{{v}}</button></div>
<div>下一批开始覆盖 x 的时刻</div>
<div class="choose"><button v-for="(v,i) in ['写完输入','归约完成','消费完毕']" :key="v" :aria-pressed="point===i" @click="point=i">{{v}}</button></div>
<div class="timeline">
<div v-for="(v,i) in ['写 x','求和','读结果']" :key="v" :class="{bad:bad&&i===point+1}">{{v}}</div>
<span :style="{gridColumn:point+1}">↑ 覆盖</span>
</div>
<div class="readout" aria-live="polite" :class="{bad}">{{bad?'存在覆盖风险':'可以复用 x'}}。{{!point?'通信还要读 x。':inplace?'消费者要从 x 读取归约结果。':'消费者只从 y 读取归约结果。'}}</div>
<figcaption>假定只存在图中的三个使用者。箭头落在当前阶段的右边界。覆盖风险指依赖缺失，个别运行仍可能读到正确值。</figcaption>
  </figure>
</template>
<style scoped>
.timeline{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px}.timeline div{background:var(--vp-c-bg);padding:10px 0;border:1px solid var(--line);text-align:center;border-radius:6px}.timeline div.bad{border-color:var(--warm)}.timeline span{grid-row:2;text-align:right;font-size:13px;color:var(--accent)}
</style>
