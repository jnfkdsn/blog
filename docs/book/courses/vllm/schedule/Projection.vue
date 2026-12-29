<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const i=ref(0)
const data=[
  [48,111,15,63,111,64,112,'目标 112 尚未进入模型，但编号已经知道。最后一行的分数也要保存。'],
  [112,128,0,112,127,113,128,'位置 128 用来预测下一项，提示计分在位置 127 收尾。']
]
const row=computed(()=>data[i.value])
</script>
<template>
  <figure class="ve" aria-label="从行 63 开始的分块计分，按位置核对两批的工作">
    <div class="controls">
      <button v-for="k in [0,1]" :key="k" type="button" :aria-pressed="k===i" @click="i=k">{{k?'第二批':'第一批'}} · 第 {{11+k}} 轮</button>
    </div>
    <div aria-live="polite">
      <div class="subtitle"><b>主干输入 {{row[0]}}–{{row[1]}}</b><span>提示投影 {{row[1]-row[0]+1}} 行</span></div>
      <div class="strip" aria-hidden="true">
        <span v-if="row[2]" class="accent" :style="{flex:row[2]}"></span>
        <span class="history" :style="{flex:row[4]-row[3]+1}"></span>
        <span v-if="i" class="accent" style="flex:1"></span>
      </div>
      <div class="subtitle"><b class="label">保留 {{row[4]-row[3]+1}} 行</b><span class="extra">{{i?'去掉末行':'去掉前 15 行'}}</span></div>
      <div class="pair">
        <div class="box">预测行<br><b>{{row[3]}}–{{row[4]}}</b></div>
        <div class="box">目标位置<br><b>{{row[5]}}–{{row[6]}}</b></div>
      </div>
      <div class="line">{{row[7]}}</div>
      <div class="line">{{i?'合并 49 + 16 项，交付 65 项。':'暂存 49 项，尚未交付。'}}</div>
    </div>
    <figcaption>每条色带画出当前批次的全部提示投影。采样另取本批末行做一次投影，只有第二批产生有效续写。</figcaption>
  </figure>
</template>
