<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const step=ref(2)
const done=computed(()=>step.value>=2)
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一个设备输出有下载与检查两个读者</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['刚提交','取消旧 A','下载完成','检查结束']" :key="label" :aria-pressed="step===i" @click="step=i">{{ label }}</button></div>
    <div class="pair wide"><div>提交快照<br>行 0 → A 第 7 代<br>行 1 → B 第 4 代</div><div class="lit">当前批次<br>行 0 → {{step?'B 第 4 代':'A 第 7 代'}}<br>行 1 → {{step?'A 第 8 代':'B 第 4 代'}}</div></div>
    <div class="meter">仍读设备输出的操作<div class="stepbar"><span :class="{yes:!done}">{{done?'下载结束':'下载中'}}</span><span :class="{yes:step<3}">{{step===3?'检查结束':'检查中'}}</span></div></div>
    <div class="result" aria-live="polite">{{done?'丢弃旧 A 的 11，B 可发布 882。':'主机尚不可读取。'}}{{step===3?'设备输出可以复用。':'设备输出仍被占用。'}}</div>
  </div>
  <figcaption>模拟下载中途发生取消，另一个检查任务更晚完成。请求的新代次和旧操作持有的地址可以同时存在。</figcaption>
</figure>
</template>
