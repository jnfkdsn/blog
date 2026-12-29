<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const size=ref(32)
const seq={32:[[17,15,0],[1,31,0],[1,9,9],[1,1,0]],64:[[17,47,0],[1,8,9],[1,1,0],[1,0,0]]}
const rows=computed(()=>seq[size.value].map(counts=>({counts,sum:counts.reduce((a,b)=>a+b,0)})))
const names=['A','B','C']
</script>
<template>
  <figure class="ve" aria-label="两次实测中四轮模型调用的输入分配">
    <div class="controls"><button v-for="s in [32,64]" :key="s" type="button" :aria-pressed="size===s" @click="size=s">预算 {{s}} 行</button></div>
    <div class="dim">按调度次序画出各请求得到的行数。灰色部分为本批剩余额度。</div>
    <div aria-live="polite">
      <div v-for="({counts,sum},i) in rows" :key="i" class="line">
        <div class="subtitle"><b>第 {{i+1}} 轮</b><span>{{sum}} / {{size}} 行</span></div>
        <div class="strip" aria-hidden="true">
          <template v-for="(v,k) in counts" :key="k"><span v-if="v" :style="{flex:v}" :class="['solid','history','accent'][k]"></span></template>
          <span v-if="size>sum" :style="{flex:size-sum}"></span>
        </div>
        <div class="track">
          <span v-for="(v,k) in counts" :key="k" :class="['focus','label','extra'][k]">{{names[k]}} {{v? v+' 行': k===2 && i===0?'未到达':k===2 && i===1?'等待':'已结束'}}</span>
        </div>
      </div>
    </div>
    <figcaption>共 85 行。B 的提示在第 {{size===32?3:2}} 轮完成，C 在同一轮首次加入并结束。A 的四次预测形成串行依赖。</figcaption>
  </figure>
</template>
