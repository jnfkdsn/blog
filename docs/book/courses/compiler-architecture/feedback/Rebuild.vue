<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const after=ref(true),two=ref(true)
function jump(side){after.value=side;two.value=side}
const prefix=computed(()=>after.value?[0,1,2,3]:[0,1,2])
const rest=computed(()=>two.value?[4]:[3,4])
</script>
<template>
  <Diagram title="从退出记录恢复解释器">
    <div class="switches">
      <button :aria-pressed="!after" @click="jump(false)">退出 1 · 写出前</button>
      <button :aria-pressed="after" @click="jump(true)">退出 2 · 写出后</button>
    </div>
    <div class="line"><div class="node mono">p = 4</div><span class="arrow">→</span><div class="node now">i = 3<span class="sub" v-if="two">k = 7</span></div><div class="node mono">total = 9</div><span class="arrow">→</span><div class="node now">s = 9</div></div>
    <label><input type="checkbox" :checked="after!==two" @change="two=!two">误用另一处的恢复映射</label>
    <div aria-live="polite">
      <div class="boxes mono" style="--cols:1">
        <div v-if="two" class="mark">step　S2(3,9,7)　先查表</div>
        <div :class="{mark:!two}">main　{{two?'M1(3,9)　等待返回':'M0(3,9)　再进循环体'}}</div>
      </div>
      <div class="sub">左边已经发生，右边将由解释器追加。</div>
      <div class="rail"><strong>日志</strong><span class="mono">{{prefix.join('　')}}</span>│<span class="mark mono">{{rest.join('　')}}</span></div>
      <div class="note" :class="{alert:after!==two}">结果 39。{{after===two?'每项事件恰好一次。':after?'已发出 3，又从轮首经过 S1。':'还没经过 S1 就从 S2 开始，缺了 3。'}}</div>
    </div>
  </Diagram>
</template>
