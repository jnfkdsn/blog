<script setup>
import {ref,computed} from 'vue'
import '../recovery/trace.css'
const mode=ref(1)
const cases=[
  {title:'来自两行',keys:['B0','A0'],ids:[1,0],initial:[2,1],steps:[[[2,1],3,'两张尾页各有一个所有者，分别就地写入。']],after:[2,1]},
  {title:'同父并批',keys:['A0','A1'],ids:[0,0],initial:[1,1],steps:[[[2,3],4,'两个孩子尚未提交，旧表都指向页 1。两个写入各复制一份有效前缀。']],after:[2,3]},
  {title:'同父依次',keys:['A0','A1'],ids:[0,0],initial:[1,1],steps:[[[2,null],3,'A0 先复制出页 2。此时 A1 仍然读页 1。'],[[null,1],3,'A0 已提交。A1 独占原尾页 1，可以直接写。']],after:[2,1]}
]
const c=computed(()=>cases[mode.value])
</script>
<template>
<figure class="restore-fig">
  <strong>两条分支下一次写到哪一页</strong>
  <div class="opts"><button v-for="(v,i) in cases" :key="i" :aria-pressed="mode===i" @click="mode=i">{{v.title}}</button></div>
  <div aria-live="polite">
    父行 [{{c.ids.join(', ')}}] · 释放父请求后
    <div class="cells"><span class="blue" v-for="(k,i) in c.keys" :key="k">{{k}} 读 [0, {{c.initial[i]}}]</span></div>
    <div v-for="([ids,total,reason],turn) in c.steps" :key="turn">
      第 {{turn+1}} 批 · 提交前占 {{total}} 页
      <div class="cells"><span v-for="(id,i) in ids" :key="i" :class="id==null?'':id===c.initial[i]?'teal':'gold'">{{c.keys[i]}} {{id==null?'本批不写':'→ 页 '+id}}</span></div>
      {{reason}}
    </div>
    <div class="note">全部提交后的两张页表
      <div class="cells"><span class="blue" v-for="(k,i) in c.keys" :key="k">{{k}} [0, {{c.after[i]}}]</span></div>
    </div>
  </div>
  <figcaption>页 0 始终共享。绿色为原页写入，橙色为申请尾页副本后写入。图中只计两个孩子写入数字的这一轮。</figcaption>
</figure>
</template>
