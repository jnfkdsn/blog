<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const labels=['两次追加','同槽换主','跨轮读取','并行读历史']
const i=ref(1)
const item=computed(()=>[
 ['C 写 (0,0–2)','A 写 (1,0)','无交集','已分好页且各自输入就绪时，单看物理位置可以换序。'],
 ['B 读 (1,0)','A 写 (1,0)','读后写','先让 B 读完旧内容。提前换页表不能替已经发出的读取保留数据。'],
 ['A 写 (2,15)','A 读页 2','写后读','第二轮的查询要用上一轮写入的键和值。'],
 ['读取前缀 (2,0–7)','读取前缀 (2,4–9)','只有读取重叠','相交的四个位置没有写入，读取之间无需据此排序。']
][i.value])
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">只检查一对调用的存储冲突</div>
    <div class="controls"><button type="button" v-for="(label,j) in labels" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div>
    <div class="pair wide"><div>较早的操作<br><b>{{item[0]}}</b></div><div>较晚的操作<br><b>{{item[1]}}</b></div></div>
<div class="result" aria-live="polite"><b>{{item[2]}}</b>　{{item[3]}}</div>
  </div>
  <figcaption>前三组从两轮轨迹取出部分访问，最后一组是对照。另有数据依赖或其他副作用时还需继续检查。</figcaption>
</figure>
</template>
