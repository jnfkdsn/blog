<script setup>
import { computed, ref } from 'vue'
const i = ref(0)
const rows = [
 ['return · r · a · z',0,0,'第一轮。先看返回操作，它不属于加法模式的根。'],
 ['r · a · z',0,0,'取出 r，将尝试匹配 a+a。'],
 ['a · z',1,0,'a 不是常量零。接着试 a 的定义 x+0。'],
 ['r · z',2,1,'a 被替换。r 的两处输入都改成了 x，r 再次入队。'],
 ['z',3,1,'r 的新输入 x+x 仍不匹配。z 已没有使用。'],
 ['空',3,1,'z 被直接删掉。第一轮改动了 IR，需要重建工作表。'],
 ['return · r',3,1,'第二轮。先取出返回操作。'],
 ['r',3,1,'最后再看一次 r。'],
 ['空',4,1,'第二轮没有变化。两轮合计四次尝试，一次成功。']
]
const row = computed(() => rows[i.value])
</script>

<template>
<div class="bench">
    <div class="bar"><button @click="i=Math.max(i-1,0)">上一步</button>
      <button @click="i=(i+1)%rows.length">{{i===8?'重新开始':'下一步'}}</button> {{i}} / 8</div>
    <div aria-live="polite">
      <div class="flow">
        <div><small>工作表 · 先取左端</small><b class="mono">{{row[0]}}</b></div>
        <div><small>模式计数</small>尝试 {{row[1]}}　成功 {{row[2]}}</div>
      </div>
      <div class="mono"><span v-if="i<5">z = 0<br></span><span v-if="i<3">a = x + z<br></span>
        r = {{i<3?'a + a':'x + x'}}<br>return r</div>
      <div class="result">{{row[3]}}</div>
    </div>
  </div>
</template>

<style scoped>
@import './workbench.css';

</style>
