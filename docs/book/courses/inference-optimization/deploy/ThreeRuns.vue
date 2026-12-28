<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const i=ref(0)
const data=[['未编译',33,404],['编译后逐个提交',64,318],['编译后分段重放',64,318]]
const ids=computed(()=>[[0,2],[1,2],[0,1]][i.value])
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">比较哪两条路径才能单独检验重放？</div>
    <div class="controls"><button v-for="(s,j) in ['通常配置','仅切换重放','都不重放']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
    <div v-for="j in ids" :key="j" class="meter">
      <div class="readout"><span>{{data[j][0]}} · {{data[j][1]}} 行</span><b>{{data[j][2]}} 个内核</b></div>
      <div class="track"><i :style="{width:data[j][2]/404*100+'%'}"/></div>
    </div>
    <div class="result" aria-live="polite">{{['程序、行数和提交方式都变了。','同程序、同行数。253 次内核启动改为 29 次图启动。','还差编译与行数两个因素。'][i]}}</div>
  </div>
  <figcaption>横条表示首轮全部设备内核数，只比较这三份记录。更少的内核并不自动对应更短的执行时间。</figcaption>
</figure>
</template>
