<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
import record from '../../../../../examples/inference-systems/results/speculation/hybrid.json'
const opts=['none','recurrent_states','conv_states','both']
const r=ref(false), c=ref(true)
const value=computed(()=>record.successor[opts[Number(r.value)+2*Number(c.value)]])
</script>

<template>
  <figure class="restore-fig">
    <strong>完整注意力 KV 均已裁到 33 项</strong>
    <div class="opts">
      <button :aria-pressed="r" @click="r=!r">保留错误递推状态</button>
      <button :aria-pressed="c" @click="c=!c">保留错误卷积历史</button>
    </div>
    <div class="cells">
      <span class="blue">输入<br>3709</span>
      <span class="teal">首选编号<br>{{ value.top }}</span>
      <span :class="value.tv?'gold':'teal'">分布 TV<br>{{value.tv.toFixed(5)}}</span>
    </div>
    <div class="note" aria-live="polite">{{record.layers}} 层中有 {{value.different_layers}} 层的状态与干净执行不同。{{value.tv?'只比较首选会漏掉差异。':'完整状态和分数均已恢复。'}}</div>
    <figcaption>分别切换两种污染。读取 Qwen3.5-2B 的四组设备记录，比较相同输入后的状态和下一行预测。</figcaption>
  </figure>
</template>
