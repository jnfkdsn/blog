<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const labels=['同步即时','异步即时','异步编译','异步修改']
const data=[
 [[0.33,23.75],[26.97,47.86],[26.7,26.8],[2.71,23.91],[23.92,26.65],[27.11,48.02]],
 [[.33,29.01],[30.53,52.28],[53,53.10],[2.72,29.20],[29.20,32.47],[32.31,52.55]],
 [[.36,13.17],[14.28,15.51],[25.41,25.51],[3.35,22.46],[22.47,25.37],[25.16,38.25]],
 [[.28,22.08],[23.28,24.54],[25.29,25.39],[1.95,22.19],[22.26,24.99],[24.89,36.93]]]
const names=['首批提交','次批提交','首批确认','首批前向','首批采样','次批前向']
const i=ref(1)
const entries=computed(()=>data[i.value].map(([a,b],j)=>({s:names[j],a,b})))
</script>

<template>
<figure class="ve vc gen rgx" data-demo="TimelineRows">
<div class="controls"><button v-for="(s,j) in labels" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="tape">主机 · 右侧为结束时刻，单位 ms</div>
<template v-for="({s,a,b},j) in entries" :key="s">
<div class="tape" v-if="j===3">设备 · 统一时间轴 0–56 ms</div>
<div class="run"><span>{{s}}</span><div><i :class="{hot:j===2,cool:j>=3}" :style="{marginLeft:a/56*100+'%',width:(b-a)/56*100+'%',minWidth:'2px'}"></i></div><b>{{b.toFixed(2)}}</b></div>
</template>
<div aria-live="polite" class="readout">首批采样相关设备活动结束于 {{entries[4].b.toFixed(2)}} ms，主机从 {{entries[2].a.toFixed(2)}} ms 开始确认首批。{{i===1?'第二批前向已结束，采样相关活动仍在进行。':i===0?'确认后才提交第二批。':'第二批已提交，设备仍在执行。'}}</div>
<figcaption>四次独立跟踪。提交为主机的 execute_model 调用，设备条覆盖关联活动的最早开始到最晚结束，允许其中有空隙。极短事件以最小可见宽度绘出。</figcaption>
</figure>
</template>
