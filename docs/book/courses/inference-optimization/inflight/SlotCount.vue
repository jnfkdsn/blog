<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const mode=ref(0)
const gap=ref(0)
const h=computed(()=>mode.value?3:2)
const p=computed(()=>mode.value?3:5)
const interval=computed(()=>gap.value+p.value)
const life=computed(()=>h.value+p.value+(mode.value===2?h.value:0))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一类缓冲的占用区间与分配份数</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['2、5、2 分开','3、3、3 分开','3、3、3 成对']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <label>启动间隔 {{ interval }}<input type="range" v-model.number="gap" min="0" max="6"></label>
    <div v-for="i in 4" :key="i" class="track"><span>批 {{i-1}}</span><div class="lane"><i :style="{left:((i-1)*interval)/(3*interval+life)*100+'%',width:life/(3*interval+life)*100+'%'}"></i></div><b>[{{(i-1)*interval}}, {{(i-1)*interval+life}})</b></div>
    <div class="result" aria-live="polite">占用 {{life}} 个时间单位，{{mode===2?'整对':'单类'}}至少 {{Math.ceil(life/interval)}} 份。</div>
  </div>
  <figcaption>三个数依次是上传、计算和下载耗时。分开时画输入，输出平移一段时间，所需份数相同。假定资源独立。</figcaption>
</figure>
</template>

<style scoped>
.track{display:grid;grid-template-columns:38px 1fr 68px;align-items:center;gap:6px;font-size:13px;margin:4px 0}
</style>
