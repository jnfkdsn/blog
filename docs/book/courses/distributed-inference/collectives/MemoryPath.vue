<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const mode=ref(1)
const paths=[['GPU A','NVSwitch','GPU B'],['GPU A','源网卡','网络','目标网卡','GPU B'],['GPU A','源主机内存','源网卡','网络','目标网卡','目标主机内存','GPU B']]
const path=computed(()=>paths[mode.value])
</script>
<template>
  <figure class="di" data-demo="MemoryPath">
<div class="choose"><button v-for="(s,i) in ['机内交换','网卡直达','主机中转']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
<div class="flow"><template v-for="(s,i) in path" :key="s"><b v-if="i">→</b><span :class="{mark:s.includes('内存'),pick:s.includes('网卡')}">{{s}}</span></template></div>
<div class="readout" aria-live="polite">网络载荷 {{mode?'M':'0'}}，两侧主机中转缓冲共读写 {{mode===2?'4 M':'0'}}。{{['只画经过交换机的普通转发。','假设源和目标都能直接访问注册的 GPU 内存。','每侧各写入一次、读出一次。'][mode]}}</div>
<figcaption>仅展示大块载荷经过的关键部件。箭头可以包含多条物理链路，没有画控制消息。</figcaption>
  </figure>
</template>
