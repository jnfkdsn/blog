<script setup>
import {ref,computed} from 'vue'
import data from '../../../../../examples/inference-optimization/results/capture/qwen.json'
import './panels.css'
const i=ref(2)
const labels=['A、B','C、A','旧下标','跨步视图','打开缩放','回到 A、B']
const records=data.data.tail.records
const row=computed(()=>records[i.value])
const versions=computed(()=>records.slice(0,i.value+1).filter(r=>r.new.length))
const why=[
 'Dynamo 首次把 FX 图模块交给后端，后端返回执行它的函数。',
 '两份隐藏状态和下标的内容都换了，守卫仍满足。',
 '第一个投影行误取了 C 的开头。按新的实参执行没有出错，调用者传入的行号错了。',
 '恢复正确下标，但下标在底层存储中相隔两个元素。原版本要求步长为 1。',
 '步长为 1 的旧版本只适用于不缩放。现在要在末尾保留乘法。',
 '第一份程序仍适用。此前产生其他版本没有让它失效。'
]
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">六次调用与版本选择</div>
  <div class="controls"><button v-for="(v,k) in labels" :key="k" :aria-pressed="i===k" @click="i=k">{{k+1}} · {{v}}</button></div>
  <div class="canvas">take = [{{row.take.join(', ')}}]　步长 {{row.stride}}　{{row.scale?'缩放':'不缩放'}}</div>
  <div class="meter" v-for="v in versions" :key="v.new[0]">
   图 {{v.new[0]}} · 步长 {{v.stride}} · {{v.scale?'缩放':'不缩放'}}　
   <b v-if="v.new[0]===row.run[0]">{{row.new.length?'新建并执行':'复用'}}</b>
   <span v-else class="note">条件不符</span>
  </div>
  <div class="result" aria-live="polite">{{why[i]}}</div>
 </div>
 <figcaption>每个按钮回到记录中的一次调用，版本列表包含此前及当次建立的图。切换按钮只回看这份记录。</figcaption>
</figure>
</template>
