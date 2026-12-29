<script setup>
import '../schedule/schedule.css'
import { ref, computed } from 'vue'
const i=ref(4)
const data=[[2,0,128,128,64],[2,64,128,128,64],null,null,[3,128,129,129,1],[3,129,129,130,1],[3,130,129,131,1]]
const q=computed(()=>data[i.value])
</script>

<template>
<figure class="ve" data-demo="StateTimeline">
<div class="controls"><button v-for="n in 7" :key="n" :aria-pressed="i===n-1" @click="i=n-1">轮 {{n}}</button></div>
<div aria-live="polite">
<div class="pair"><div class="box">槽 2　<b class="focus">{{i<2?'Q':'空闲'}}</b></div><div class="box">槽 3　<b class="label">{{i<4?'P':'Q'}}</b></div></div>
<template v-if="q">
<div class="subtitle"><b>Q · 槽 {{q[0]}}</b><span>提示 128 · 预填充 {{q[2]}} · 已知 {{q[3]}}</span></div>
<div class="strip"><span v-if="q[1]" class="history" :style="{flex:q[1]}"></span><span class="solid" :style="{flex:q[4],minWidth:'4px'}"></span><span v-if="q[3]>q[1]+q[4]" :style="{flex:q[3]-q[1]-q[4]}"></span></div>
<div class="track"><span class="label">可用历史 {{q[1]}} 项</span><span class="focus">本轮 {{q[4]}} 行</span>尚余 {{q[3]-q[1]-q[4]}} 行</div>
<div class="box space">位置 {{q[1]}} · {{i<2?'读提示中的编号 '+(500+q[1]):i===4?'重新登记的第 129 项，编号 198':'读上轮采样的编号 '+(i===5?220:16)}}</div>
</template>
<div v-else class="box space">Q 仍有 129 项已知编号。{{i===2?'抢占后它已经没有执行器状态槽。':'本轮尚无足够的页恢复计算。'}}</div>
</div>
<figcaption>第 9 章的 P、Q，按本轮消息处理后的状态显示。条带只画 Q，单行适当放宽。被抢占期间已知编号仍由核心保留。</figcaption>
</figure>
</template>
