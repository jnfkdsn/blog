<script setup>
import {computed, ref} from 'vue'
import Panel from './Panel.vue'
const pair = ref(false)
const step = ref(5)
const rows = computed(()=>[
  ['入口检查后',0,0,0,'输入、权重和偏置已在 %0、%1、%2。'],
  ['为乘积准备 %4',1,0,0,'存储已分配，张量已经建立。%3 放下原来的存储引用。'],
  ['matmul 写 %4',2,0,0,'第 1 行第 2 列的乘积为 −16。'],
  ['为加法准备 %6',2,1,0,'此时要同时容纳乘积和加法输出。'],
  ['add 写 %6',2,2,0,'读取 −16，加 2 后写出 −14。'],
  [pair.value?'保留 %4':'清空 %4',pair.value?2:0,2,0,pair.value?'这里没有清空指令，后面还要用 %4 组装结果。':'乘法结果已没有使用者。此处只追踪 VM 中的引用。'],
  ['为激活准备 %8',pair.value?2:0,2,1,'新槽已指向结果空间，尚无有效的激活结果。'],
  ['relu 写 %8',pair.value?2:0,2,2,'读取 −14，在 %8 对应位置写出 0。'],
  ['清空 %6',pair.value?2:0,0,2,'加法输出已用完。'],
  [pair.value?'组装并交付 (%4, %8)':'交付 %8',pair.value?2:0,0,2,'这里显示返回前的状态。返回的张量可以在调用帧消失后继续存活。']
])
const current = computed(()=>rows.value[step.value])
const count = row => row.slice(1,4).filter(Boolean).length
const peak = computed(()=>Math.max(...rows.value.slice(0,step.value+1).map(count))*16)
</script>
<template>
  <Panel title="单输出与双输出 · 逐步对读 VM 里的三个张量">
    <div class="switches">
      <button :aria-pressed="!pair" @click="pair=false">只交付 Y</button>
      <button :aria-pressed="pair" @click="pair=true">交付 C 和 Y</button>
    </div>
    <div aria-live="polite">
      <b>{{step+1}} / {{rows.length}} · {{current[0]}}</b>
      <div class="line">
        <div v-for="(label,i) in ['%4 · C','%6 · Z','%8 · Y']" :key="label"
             class="node" :class="{now:current[i+1]===2}">
          <span class="mono">{{label}}</span>
          <div>{{current[i+1]===2?['−16','−14','0'][i]:current[i+1]?'尚未写入':'空槽'}}</div>
        </div>
      </div>
      <div class="note">{{current[4]}}</div>
      <div class="row"><b>持有数据</b><span>当前 {{16*count(current)}} B · 到此最多 {{peak}} B</span></div>
    </div>
    <div class="switches">
      <button :disabled="step===0" @click="step--">上一步</button>
      <button :disabled="step===rows.length-1" @click="step++">下一步</button>
      <button @click="step=0">回到入口</button>
    </div>
    <span class="sub">每格仅展示矩阵第一行第二列。容量按整份张量计。将分配和建立张量合为一步，切换返回方式保留当前进度。</span>
  </Panel>
</template>
