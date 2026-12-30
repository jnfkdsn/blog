<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const cut=ref(false), full=ref(false)
const drop=computed(()=>cut.value&&!full.value)
const rows=computed(()=>drop.value?1:27)
</script>
<template>
  <figure class="di" data-demo="LastConsumer">
<div class="choose"><button v-for="(t,i) in ['只预测下一词','要全部末层状态']" :key="t" :aria-pressed="full===!!i" @click="full=!!i">{{t}}</button></div>
<div class="choose"><button v-for="(t,i) in ['原程序','尝试提前裁剪']" :key="t" :aria-pressed="cut===!!i" @click="cut=!!i">{{t}}</button></div>
<div class="state">
  <div v-for="(label,i) in ['最后一层存入 K、V','注意力输出投影的求和','前馈下投影的求和']" :key="label">
    {{label}} · {{i?rows:27}} 行
    <div class="strip"><i v-for="n in 27" :key="n" :class="{on:!i||n===27||!drop}"></i></div>
  </div>
</div>
<div class="readout" aria-live="polite">每秩 57 次，输入合计 {{((55*27+2*rows)*4096).toLocaleString('en-US')}} 字节。{{drop?'末行仍能访问 27 项键值。':cut?'前 26 行仍有消费者，保留计算。':'最后两次也计算全部行。'}}</div>
<figcaption>每格为一个提示位置。只改变末层输出所需的行数，历史完全保留。</figcaption>
  </figure>
</template>
<style scoped>
.strip {display:grid;grid-template-columns:repeat(27,1fr);gap:2px;margin:5px 0 12px}.strip i{background:var(--line);height:21px;border-radius:3px}.strip i.on{background:var(--accent)}
</style>
