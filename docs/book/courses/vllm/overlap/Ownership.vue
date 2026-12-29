<script setup>
import './overlap.css'
import { computed, ref } from 'vue'
const selected=ref('B'), n=ref(3)
const stops=['首批前向后','首批入队','第二批前向后','首批确认','交付 B 后','交付 A 后','清理后']
const hold=['A、B','','A','','','','']
const queue=['空','①','①','②','②','③（零行）','空']
const tip=[
 '采样将从临时对象中取得隐藏状态。此刻首批还没有采样结果。',
 '采样入口已经取走前向结果。队列保留取回输出所需的引用。',
 'A 独自前进一行。B 已经预订了唯一一次输出，不再加入本批。',
 '第二批已入队，第一批刚确认。B 的两张页已可用，前端尚未处理结束通知。',
 'B 已交付，槽 2 仍有 B 的映射。下一份决定将移除它。',
 '决定 ③ 清理 B，确认 ② 才得到 A 的末项。槽 3 仍属于 A。',
 '额外驱动至队列为空。决定 ④ 清理了 A。'
]
const view=computed(()=>{
 const a=selected.value==='A', k=n.value
 const alive=k<(a?5:3), waiting=k<(a?5:4), slot=k<(a?6:5)
 return {
  front: waiting?(a && k===4?'已交付 6602，仍在等待末项':'仍登记着输出接收者'):(a?'已交付 6602、11，已移除':'已交付 12095，已移除'),
  core: alive?(a?'已知 '+(k>=3?17:16)+' 项 · 页 '+(k>=2?'1、4':'1'):'已知 17 项 · 页 2、3'):'请求已移除，页引用已归还',
  runner: slot?'仍映射到槽 '+(a?'3':'2'):'已无槽映射',
  input: hold[k]?'前向结果中保留批输入 '+hold[k]:'采样入口所用的临时字段为空'
 }
})
</script>

<template>
<figure class="ve" data-demo="Ownership" aria-label="沿请求和时刻查看前端、核心和执行端">
<div class="controls">
<button v-for="k in ['A','B']" :key="k" :aria-pressed="selected===k" @click="selected=k">请求 {{k}}</button>
</div>
<div class="controls">
<button v-for="(s,i) in stops" :key="s" :aria-pressed="n===i" @click="n=i">{{s}}</button>
</div>
<div aria-live="polite">
<div class="pathway">
<div class="box"><b class="head">前端 · OutputProcessor</b>{{selected}}　{{view.front}}</div>
<div class="route">↓ 请求与撤销　↑ 输出　·　本次直接调用，独立核心可经 IPC</div>
<div class="box"><b class="head">核心 · Scheduler</b>{{selected}}　{{view.core}}
<div class="line"><b>EngineCore 在途队列</b>　{{queue[n]}}</div></div>
<div class="route">↓ Executor 调用 Worker　↑ 通过 Future 取结果</div>
<div class="box device"><b class="head">执行端 · Model Runner V2</b>{{selected}}　{{view.runner}}
<div class="line">{{view.input}}</div>
<div class="dim">设备依赖　采样 → 更新上次编号 → 构造下批输入</div></div>
</div>
<div class="hint label">{{tip[n]}}</div></div>
<figcaption>按 duo 记录还原主机观察点。页号是核心分配的编号，槽映射取自 Runner。图中箭头不表示设备耗时。</figcaption>
</figure>
</template>
