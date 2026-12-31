<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["一套缓冲","两套缓冲","主机等计数","争用计算资源"]
const rows=computed(()=>[
 [[0,3,3,8,8,10],[10,13,13,18,18,20]],
 [[0,3,3,8,8,10],[3,6,8,13,13,15]],
 [[2,5,5,10,10,12],[7,10,10,15,15,17]],
 [[0,3,3,14,14,16],[3,6,14,19,19,21]]
][pick.value])
const bounds=(i,j)=>({left:rows.value[i][j]/21*100+'%',width:(rows.value[i][j+1]-rows.value[i][j])/21*100+'%'})
</script>

<template>
  <figure class="di cp ep" data-demo="OverlapEP">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="tally"><span>0</span><span>7</span><span>14</span><span>21</span></div>
    <div v-for="(items,lane) of [[[0,0],[0,4],[1,0],[1,4]],[[0,2],[1,2]]]" :key="lane">
      <div class="note">{{lane?'专家计算':'通信 · 分发 D 与回送 C'}}</div>
      <div class="ruler">
        <i v-for="[i,j] of items" :key="i+'-'+j" :style="bounds(i,j)" :class="{alt:i===1}">{{'DFC'[j/2]}}{{i}}</i>
      </div>
    </div>
    <div class="readout" aria-live="polite">第一批在 {{rows[0][5]}} 返回，两批共 <strong>{{rows[1][5]}} 拍</strong>。{{['复用一份缓冲。','第二次分发与首次计算并行。','每批分发前都需要两拍准备。','首批计算延长六拍。'][pick]}}</div>
    <figcaption>横轴单位为假设的时间拍。数字 0 和 1 区分两批。空白只表示这条资源没有图中任务。</figcaption>
  </figure>
</template>
