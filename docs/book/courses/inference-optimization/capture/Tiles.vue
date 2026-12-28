<script setup>
import {computed,ref} from 'vue'
import data from '../../../../../examples/inference-optimization/results/capture/shapes.json'
import './panels.css'
const n=ref(4)
const g=computed(()=>Math.ceil(n.value/4))
const record=k=>data.data.cases[k].records.find(r=>r.n===n.value)
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">四行一组，哪一步产生长度为 1 的维度</div>
  <label>有效行 n = <b>{{n}}</b><input type="range" min="2" max="16" v-model.number="n"></label>
  <div class="matrix"><span v-for="i in 4*g" :key="i" :class="i>n?'missing':'chip'">{{i>n?'补':i-1}}</span></div>
  <div class="pair wide">
   <div><b>检查余数</b><br>{{n}} % 4 = {{n%4}}<br>{{n%4?'直接逐行求和':'重排成 '+g+' 组'}}</div>
   <div><b>先填充</b><br>补 {{4*g-n}} 行<br>重排成 {{g}} 组</div>
  </div>
  <div class="result" aria-live="polite">
   {{g===1?'填充后的组数是 1。':'填充后的组数至少为 2。'}}
   <span v-if="record('grouped')">实测输入 {{n}} 行时，按余数分支执行图 {{record('grouped').run[0]}}，填充路径执行图 {{record('padded').run[0]}}。</span>
   <span v-else>这个行数只演示形状推导，没有对应的设备或编译记录。</span>
  </div>
 </div>
 <figcaption>每一横排表示一组，格内数字为有效行号。8、12、7、9、4 行有 CPU 捕获记录。两种写法各自给图编号。</figcaption>
</figure>
</template>
<style scoped>
.matrix{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;margin:8px 0 12px;text-align:center}
.matrix span{padding:4px}.missing{border:1px dashed var(--rule);border-radius:5px;color:var(--quiet)}
</style>
