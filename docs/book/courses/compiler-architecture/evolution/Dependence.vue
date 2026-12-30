<script setup>
import { ref,computed } from 'vue'
import Diagram from '../planning/Diagram.vue'
const last=ref(2)
const prefix=ref(true)
const p=computed(()=>1/(1+Math.exp(last.value)))
</script>
<template>
  <Diagram title="只看到第一列时，还可能有哪两种结果？">
    <div class="switches">
      <button v-for="v in [true,false]" :key="String(v)" :aria-pressed="prefix===v" @click="prefix=v">{{v?'只读第一列':'读完整行'}}</button>
    </div>
    <div class="switches">第二列分数
      <button v-for="x in [0,2]" :key="x" :aria-pressed="last===x" @click="last=x">{{x}}</button>
    </div>
    <div class="boxes"><div class="node now">Z₀ = 0</div><div class="node" :class="{faint:prefix}">{{prefix?'Z₁ 未读':'Z₁ = '+last}}</div></div>
    <div class="row"><strong>ReLU</strong><span>第一项已定为 0</span></div>
    <div class="row"><strong>Softmax</strong>
      <div>
        <template v-for="x in [0,2]" :key="x">
          <div v-if="prefix||x===last">若 Z₁ = {{x}}，第一项为 {{(1/(1+Math.exp(x))).toFixed(4)}}
            <div class="track"><i :class="{first:!prefix}" :style="{width:100/(1+Math.exp(x))+'%'}"></i></div>
          </div>
        </template>
      </div>
    </div>
    <div class="note" aria-live="polite">{{prefix?'切换第二列的实际值。此刻程序读到的内容没有变化，两种答案都要保留。':'现在可以交付第一项 '+p.toFixed(4)+'。试试只改变第二列。'}}</div>
  </Diagram>
</template>
