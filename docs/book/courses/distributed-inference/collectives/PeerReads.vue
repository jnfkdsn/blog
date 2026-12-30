<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const p=ref(4), m=ref(4)
const part=computed(()=>m.value*(p.value-1)/p.value)
</script>
<template>
  <figure class="di" data-demo="PeerReads">
<div class="choose"><button v-for="v in [2,4,8]" :key="v" :aria-pressed="p===v" @click="p=v">{{v}} 卡</button></div>
<div class="choose"><button v-for="v in [4,108]" :key="v" :aria-pressed="m===v" @click="m=v">{{v}} KiB</button></div>
<div class="keys"><span>读取原始贡献</span><span>读取已完成的分片</span></div>
<div class="state">
一阶段 · {{m*(p-1)}} KiB
<div class="rail"><i style="width:100%"></i></div>
两阶段 · {{part}} + {{part}} KiB
<div class="rail"><i :style="{width:100/p+'%'}"></i><i class="alt" :style="{left:100/p+'%',width:100/p+'%'}"></i></div>
</div>
<div class="readout" aria-live="polite">每张卡少读 {{(p-2)*part}} KiB。两段之间须先发布本卡 {{m/p}} KiB 的结果。</div>
<figcaption>每卡输出均分，各行共用尺度。选择两卡时，第二种方式仍需要临时区和交接。</figcaption>
  </figure>
</template>
