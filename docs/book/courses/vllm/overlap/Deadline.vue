<script setup>
import './overlap.css'
import {ref} from 'vue'
const ready=ref(true),i=ref(2)
const events=['等第一个响应','收到旧响应','再次取第二个响应']
</script>

<template>
<figure class="ve" data-demo="Deadline">
<div class="controls"><button v-for="(x,k) in events" :key="k" :aria-pressed="k===i" @click="i=k">{{x}}</button></div>
<div class="subtitle"><span>调用 11　·　100 发出，105 截止</span></div>
<div class="scale"><span v-for="t in 7" :key="t" :class="{extra:t===6}">{{99+t}}</span></div>
<div class="strip" style="height:24px"><span v-for="j in 6" :key="j" :class="j>5?'accent':j<=[1,4,6][i]?'solid':'history'" style="flex:1"/></div>
<div class="dim">蓝色为预算内已过的时间，绿色为剩余预算，橙色为超出部分。</div>
<div class="controls note"><button v-for="(label,j) in ['最终队列有回复','最终队列为空']" :key="j" :aria-pressed="ready===(j===0)" @click="ready=j===0">{{label}}</button></div>
<div aria-live="polite">
<div class="box">现在 {{[101,104,106][i]}}　·　出队等待上限 {{[4,1,0][i]}}</div>
<div class="hint">{{i===0?'取得调用 11 的第一个结果 left。':i===1?'队列返回调用 10 的迟到回复，跳过后重新读时钟。':ready?'等待上限为 0，立即取到 right，两个结果齐备。':'等待上限为 0，当前没有回复。出队超时，RPC 失败。'}}</div>
</div>
<figcaption>按真实 collective_rpc 运行时注入的单调时钟和两个替身队列推演。时刻表示读取时钟的返回值，不是多卡实测延迟。</figcaption>
</figure>
</template>

<style scoped>
.scale {
  display: grid;
  grid-template-columns: 1fr repeat(5, 2fr) 1fr;
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  white-space: nowrap;
  text-align: center;
}
.scale span:first-child {text-align: start;}
.scale span:last-child {text-align: end;}
</style>
