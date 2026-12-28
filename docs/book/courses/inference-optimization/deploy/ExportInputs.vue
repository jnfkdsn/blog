<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const n=ref(4), b=ref(3)
const ok=computed(()=>n.value===b.value && n.value>=2 && n.value<=8)
const known=computed(()=>['1,1','2,2','4,3','8,8','9,9'].includes([n.value,b.value].join(',')))
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">同一符号约束两张表的行数</div>
    <div class="controls">
      <button v-for="[i,j] in [[4,3],[4,1],[1,1],[2,2],[8,8],[9,9]]" :key="i+','+j" :aria-pressed="i===n&&j===b" @click="n=i;b=j">{{i}} 配 {{j}}</button>
    </div>
    <div v-for="[label,size] in [['隐藏状态',n],['逐行偏置',b]]" :key="label" class="smallrow">
      <span>{{label}}</span><div class="track"><i :style="{width:size/9*100+'%'}" /></div><b>{{size}} 行</b>
    </div>
    <div class="pair wide">
      <div :class="{lit:ok}">部署端检查<br><b>{{ok?'允许执行':n!==b?'两张表行数不同':'超出 2–8 行'}}</b></div>
      <div>普通张量加法<br><b>{{n===b?'逐行相加':b===1?'广播同一行':'无法相加'}}</b></div>
    </div>
    <div class="result" aria-live="polite">{{known?'重载模块实测'+(n===b&&n<=8?'接受这一组。':'拒绝这一组。'):'仅展示广播规则，未把这一组送入导出模块。'}}</div>
  </div>
  <figcaption>每条横带以九行为满刻度。选一行配一行，比较导出模块的实际行为与部署端约定。</figcaption>
</figure>
</template>
