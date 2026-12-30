<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const degree=ref(90), equal=ref(false)
const c=computed(()=>Math.cos(degree.value*Math.PI/180))
const s=computed(()=>Math.sin(degree.value*Math.PI/180))
const show=x=>Math.abs(x)<1e-8?'0':x.toFixed(3)
</script>
<template>
<figure class="ve vc gen ext" data-demo="RotatePair">
  <div class="controls">
    <button v-for="n in [0,30,90]" :key="n" :aria-pressed="degree===n" @click="degree=n">{{n}}°</button>
    <button :aria-pressed="equal" @click="equal=!equal">两维增益相同</button>
  </div>
  <b>输入 (1, 0)　增益 (2, {{equal?2:1}})</b>
  <div class="coords" style="--columns:2">
    <span>先乘增益<br>(2, 0)</span>
    <span>先旋转<br>({{show(c)}}, {{show(s)}})</span>
    <b class="on">旋转后<br>({{show(2*c)}}, {{show(2*s)}})</b>
    <b class="live">乘增益后<br>({{show(2*c)}}, {{show((equal?2:1)*s)}})</b>
  </div>
  <div class="detail" aria-live="polite">第二维相差 {{show(equal?0:s)}}。{{equal?'两维一起缩放，旋转前后都一样。':degree?'转到第二维的部分受到的增益不同。':'位置 0 无旋转，交换两步看不出差异。'}}</div>
  <figcaption>只比较归一化的分子。角度用来说明平面旋转，不对应具体词元编号。</figcaption>
</figure>
</template>
