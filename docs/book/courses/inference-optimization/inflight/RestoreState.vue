<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import mixed from '../../../../../examples/inference-optimization/results/inflight/mixed.json'
const mode=ref(0)
const run=computed(()=>mixed.state.trials[['crop','repair conv','repair matrix','repair both','shift one'][mode.value]])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">退回长度 11，重新输入 13</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['只截短','恢复卷积','恢复矩阵','两者都恢复','恢复矩阵并重排窗口']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div class="pair">
    <div v-for="(title,k) in {keys:'K',values:'V',conv_states:'卷积',recurrent_states:'递推矩阵'}" :key="k" :class="{lit:!run.before[k]}">{{title}}<br>不同 {{run.before[k]}} / {{mixed.state.fields[k].count}} 层</div>
    </div>
    <div class="meter">后继 TV（满长为 0.25）<div class="lane"><i :style="{width:run.result.tv*400+'%'}"></i></div></div>
    <div class="result" aria-live="polite">TV {{run.result.tv.toFixed(6)}} · 最高分编号 {{run.result.top.join(' / ')}}<br>分数不同的词元数 {{run.result.changed}}<br>续写后仍不同的卷积层 {{run.after.conv_states}} / 18</div>
  </div>
  <figcaption>四个方框比较重新输入前的状态。下面比较输入后的预测，都使用从未处理落选词元的分支作参照。</figcaption>
</figure>
</template>
