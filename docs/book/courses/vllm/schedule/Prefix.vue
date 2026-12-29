<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const test=ref(0)
const cases=[
  ['改第一项','Changed',[3,4],'1111, 801…815','未指定','第二块的 16 个编号完全没动，但前一块的键不同。'],
  ['只改后缀','Y',[1,2],'800…815','未指定','位置 32 起换成另一段提示，前两块的依赖均未改变。'],
  ['加隔离标记','Isolated',[5,6],'800…815','blue','第一块的附加条件不同。标记只加在第一块，差异沿整条链传递。'],
  ['同标记再读','Again',[5,6],'800…815','blue','此前 Isolated 登记了两个键。Again 得以复用这两页。']
]
const now=computed(()=>cases[test.value])
</script>
<template>
  <figure class="ve" aria-label="实测中改变历史、后缀或共享范围时的内容键">
    <div class="controls">
      <button v-for="(row,i) in cases" :key="i" type="button" :aria-pressed="test===i" @click="test=i">{{row[0]}}</button>
    </div>
    <div class="dim">各行展示原实验的一次对照，按内容相等关系给键编号。</div>
    <div v-for="r in [['X',[1,2],'800…815','未指定'],now.slice(1)]" :key="r[0]" class="line" aria-live="polite">
      <div class="subtitle"><b>{{r[0]}}</b><span>标记 {{r[3]}}</span></div>
      <div class="pair">
        <div class="box">首块 {{r[2]}}<br><b class="label">得到键 {{r[1][0]}}</b></div>
        <div class="box">键 {{r[1][0]}} ＋ 816…831<br><b class="focus">得到键 {{r[1][1]}}</b></div>
      </div>
    </div>
    <figcaption>{{now[5]}} 本次命中 {{test===1 || test===3?32:0}} 项。</figcaption>
  </figure>
</template>
