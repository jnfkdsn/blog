<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const round=ref(0), row=ref(32)
const i=computed(()=>round.value?+(row.value>0):+(row.value>=16))
const name=computed(()=>[['A','B'],['A','C']][round.value][i.value])
const pos=computed(()=>round.value?(i.value?row.value-1:16):row.value-i.value*16)
const page=computed(()=>round.value?(i.value?15:14):i.value?12+Math.floor(pos.value/16):11)
const take=computed(()=>[[15,32],[0,3]][round.value].includes(row.value))
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">切换批次，按输入行查请求和物理槽</div>
    <div class="controls"><button v-for="(label,k) in ['第一轮 A 和 B','第二轮 A 和 C']" :key="k" :aria-pressed="round===k" @click="round=k;row=k?0:32">{{label}}</button></div>
    <label>输入行 {{row}}<input :key="round" type="range" min="0" :max="round?3:32" v-model.number="row"></label>
    <div class="pair"><div>请求 <b>{{name}}</b><br>序列位置 {{pos}}</div><div>物理页 <b>{{page}}</b><br>页内位置 {{pos%16}}</div></div>
    <div class="result" aria-live="polite">KV 写槽 {{page}} × 16 + {{pos%16}} = {{page*16+pos%16}}。{{take?'这一行还参与词表投影。':'这一行保留历史，不取分数。'}}</div>
  </div>
  <figcaption>页号取自重放记录。第一轮把行号从 15 移到 16，第二轮回到第 0 行，观察请求身份和序列位置。</figcaption>
</figure>
</template>
