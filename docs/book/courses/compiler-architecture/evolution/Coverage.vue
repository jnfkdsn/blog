<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const width=ref(4), keep=ref(true), present=ref(true)
const fits=computed(()=>present.value && width.value<=4)
</script>
<template>
  <Diagram title="同一份单输出库，两种委托范围">
    <div class="switches">列数 <button v-for="n in [4,5]" :key="n" :aria-pressed="width===n" @click="width=n">{{n}}</button>
      <button :aria-pressed="keep" @click="keep=!keep">另交付 Z</button>
      <button :aria-pressed="present" @click="present=!present">已装库</button>
    </div>
    <div class="boxes"><strong>委托全部返回值</strong><strong>宿主负责分数</strong>
      <div class="node" :class="{now:fits&&!keep}">{{fits&&!keep?'库写 Y':'通用循环'}}</div>
      <div class="node" :class="{now:fits}">{{fits?'库只读 Z，另写 Y':'通用循环'}}<span class="sub">{{keep?'宿主保留 Z':'Z 用后释放'}}</span></div>
    </div>
    <div class="note" aria-live="polite">{{!present?'没有库。两边都需可用的 CPU 路径。':!fits?'整行超过四列。独立归一化两段会改变分母。':keep?'右边的库只承担 Y。新增的 Z 要由外层交给调用者。':'只需交付 Y，两种分工都能使用库。'}}</div>
  </Diagram>
</template>
