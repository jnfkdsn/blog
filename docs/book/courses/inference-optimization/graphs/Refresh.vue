<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import run from '../../../../../examples/inference-optimization/results/graphs/modes.json'
const idx=ref(1)
const d=run.data
const cases=[['都不更新','A','B',0,d.stale],['只更新隐藏向量','C','A',0,d.wrong_pick],['两项都更新','C','A',2,d.checks.CA.eager]]
const pick=computed(()=>cases[idx.value])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">第二批 C、A 的两行词表分数</div>
    <div class="controls"><button v-for="(c,i) in cases" :key="i" @click="idx=i" :aria-pressed="idx===i">{{c[0]}}</button></div>
    <div aria-live="polite">
      <div class="readout"><span>设备上的 4 行</span><strong>take = [{{pick[3]}}, 3]</strong></div>
      <div class="stepbar">
        <span v-for="(n,i) in (idx?['C','C','C','A']:['A','B','B','B'])" :key="i" :class="{yes:i===pick[3]||i===3}">{{i}} · {{n}}</span>
      </div>
      <div class="pair wide">
        <div v-for="(v,i) in pick[4]" :key="i" :class="{lit:v.changed===0}">目标 {{i?'A':'C'}} · 实际读 {{pick[i+1]}}<br/>
          最高分编号 <strong>{{v.top[0]}}</strong>，应为 {{v.top[1]}}<br/>
          {{v.changed===0?'所有分数相同':v.changed+' 项分数不同'}}</div>
      </div>
    </div>
  </div>
  <figcaption>高亮的是本次重放实际读取的行。每个输出都和第二批普通前向的 151936 个分数逐项比较。</figcaption>
</figure>
</template>
