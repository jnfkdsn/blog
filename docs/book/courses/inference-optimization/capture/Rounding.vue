<script setup>
import {ref,computed} from 'vue'
import normal from '../../../../../examples/inference-optimization/results/capture/bridge.json'
import kept from '../../../../../examples/inference-optimization/results/capture/keep.json'
import './panels.css'
const round=ref(0), keep=ref(false)
const p=computed(()=>(keep.value?kept:normal).data.probe[round.value])
const v=computed(()=>p.value.example)
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">在乘增益之前保留一次 BF16 舍入</div>
  <div class="controls">
   <button v-for="(r,i) in ['第一轮','第二轮']" :key="i" :aria-pressed="round===i" @click="round=i">{{r}}</button>
  </div>
  <div class="canvas">行 {{v.row}}，列 {{v.col}}<br>u ≈ {{v.normalized.toFixed(9)}}　g = {{v.gain}}</div>
  <div class="controls">
   <button :aria-pressed="!keep" @click="keep=false">默认融合</button>
   <button :aria-pressed="keep" @click="keep=true">保留中间舍入</button>
  </div>
  <div class="pair wide">
   <div :class="{lit:keep}">先舍入，再乘 g<br><b>{{v.early}}</b></div>
   <div :class="{lit:!keep}">直接乘 g，再舍入<br><b>{{v.late}}</b></div>
  </div>
  <div class="result" aria-live="polite">送入矩阵乘法的值为 <b>{{v.actual}}</b>。相对普通执行，4096 个输入分量中有 {{p.norm.changed}} 个不同。乘法使用 {{p.rows}} 行，有效输出中有 {{p.test.captured8.vs_ref.changed}} 个分量不同。</div>
 </div>
 <figcaption>两种设置各有一次独立的设备采集。切换设置会同时改变生成程序，图中选取每轮最早出现差异的分量。</figcaption>
</figure>
</template>
