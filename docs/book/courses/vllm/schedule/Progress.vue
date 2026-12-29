<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const at=ref(1)
const runs=[
  [[17,0,0],[55,0,0]],
  [[18,17,1],[55,15,0]],
  [[19,18,2],[55,46,0]],
  [[20,19,3],[56,55,1]]
]
const rows=computed(()=>runs[at.value])
</script>
<template>
  <figure class="ve" aria-label="A 和 B 各轮调度前的已知长度与有效历史">
    <div class="controls">
      <button v-for="i in 4" :key="i" type="button" :aria-pressed="at===i-1" @click="at=i-1">第 {{ i }} 轮前</button>
    </div>
    <div class="dim">同一比例尺，每条轨道可放 56 项。绿色为可用历史，蓝色为待算输入。</div>
    <div aria-live="polite">
      <div v-for="([n,p,g],i) in rows" :key="i" class="line">
        <div class="subtitle"><b>{{i?'B':'A'}}　已知 {{n}} 项</b><span>已输出 {{g}} 项</span></div>
        <div class="strip" aria-hidden="true">
          <span v-if="p" class="history" :style="{flex:p}"></span>
          <span class="solid" :style="{flex:n-p}"></span>
          <span v-if="56>n" :style="{flex:56-n}"></span>
        </div>
        <div class="subtitle"><b class="label">已处理 {{p}} 项</b><b class="focus">待算 {{n-p}} 行　[{{p}}, {{n}})</b></div>
      </div>
    </div>
    <figcaption>{{['A 与 B 都还没有历史，已知项全是提示。','A 只剩刚生成的一项。B 的待算部分全是提示。','B 已处理 46 项，还没有第一个输出。','两条请求都进入单步解码，各差刚生成的一项。'][at]}}</figcaption>
  </figure>
</template>
