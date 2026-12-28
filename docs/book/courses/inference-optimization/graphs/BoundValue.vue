<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import data from '../../../../../examples/inference-optimization/results/graphs/binding.json'
const step=ref(3)
const states=[
 ['捕获','X',2,2,'模板','只记录操作，输出仍是初值。'],
 ['上传','X',2,2,'实例','已经实例化并上传，尚未启动。'],
 ['首次启动','X',2,2,'实例','读取 X 中的 2，乘 2 得 4。'],
 ['主机改绑','Y',2,2,'实例','主机变量变了，节点参数仍是 X 和 2。'],
 ['改写 X','Y',4,2,'实例','地址不变，节点从 X 读取新值 4。'],
 ['更新实例','Y',4,3,'实例','显式更新节点，现在读取 Y 中的 5，乘 3 得 15。'],
 ['原图另建实例','Y',4,2,'新实例','模板仍保留原来的一对参数，X 中的值已变。'],
 ['整图更新被拒','Y',4,3,'原实例','回到更新过的实例。结构变化被拒绝，它仍使用 Y 和 3。']
]
const row=computed(()=>states[step.value])
const r=computed(()=>row.value[3]===3?15:row.value[2]*2)
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">主机变量、节点参数和设备内存</div>
    <div class="controls"><button v-for="(s,i) in states" :key="i" @click="step=i" :aria-pressed="i===step">{{i+1}} {{s[0]}}</button></div>
    <div aria-live="polite">
      <div class="pair">
        <div>主机此刻的参数<br/><strong>p → {{row[1]}}，k = {{step&lt;3?2:3}}</strong></div>
        <div class="lit">{{row[4]}}中的参数<br/><strong>{{row[3]===3?'Y':'X'}}，k = {{row[3]}}</strong></div>
      </div>
      <div class="readout"><span>设备内存</span><span v-for="(v,j) in [row[2],5]" :key="j" :class="{chip:j===row[3]-2}">{{j?'Y':'X'}} = {{v}}</span></div>
      <div class="note">{{row[5]}}</div>
      <div class="result"><span v-if="step>=2">r = {{r}}　→　{{r+3}} + {{r*r}}　→　</span>实测 y = {{data.values[step]}}</div>
    </div>
  </div>
  <figcaption>每个按钮显示程序执行到这一步的快照。第七步用另一个实例覆盖同一输出。第八步重新启动原实例。</figcaption>
</figure>
</template>
