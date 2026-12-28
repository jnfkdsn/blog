<script setup>
import { ref } from "vue"
import "./plots.css"
const layers=ref(28), sizes=ref(7)
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">一份主干的三种计数</div>
    <div class="controls"><button v-for="i in [2,3,28]" :key="i" :aria-pressed="layers===i" @click="layers=i">{{i}} 层</button></div>
    <div class="ticks" :style="{gridTemplateColumns:'repeat('+Math.min(layers*2+1,13)+',1fr)'}">
      <span v-for="i in layers*2+1" :key="i" :class="{yes:i%2}">{{i%2?'图':'注'}}</span>
    </div>
    <label>每段捕获 {{sizes}} 种规格<input type="range" min="1" max="10" v-model.number="sizes"></label>
    <div class="pair wide"><div>分段程序<br><b>{{2*layers+1}} 个子图</b></div><div>准备的实例<br><b>{{layers+1}} × {{sizes}} = {{(layers+1)*sizes}}</b></div></div>
    <div class="result" aria-live="polite">一轮重放沿途启动 {{layers+1}} 次图，单独调用 {{layers}} 次注意力。</div>
  </div>
  <figcaption>按行阅读。图表示可捕获段，注表示注意力。每层恰好切开一次，每段都捕获全部规格。28 层、七种规格为本次实测。</figcaption>
</figure>
</template>
