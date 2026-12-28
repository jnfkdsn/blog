<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import dispatch from '../../../../../examples/inference-optimization/results/graphs/dispatch.json'
const chosen=ref(3)
const cases=['未建表','4 行解码','4 行混合','4 行级联解码','8 行混合','直接传入 5 行','4 行带 LoRA']
const c=computed(()=>dispatch.cases[chosen.value])
const key=k=>k[0]+' · '+(k[1]?'解码':'通用')+' · '+(k[2]?'有':'无')+' LoRA'
const reason=['尚未启用查找。','命中专用整图。','没有一般批次整图，分段表中有 4。','跳过整图，按通用键查询分段。','8 只登记在分段表。','查找阶段不自行填充到 8。','两张表都没有活动适配器的键。']
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一份策略怎样处理不同的批次描述</div>
    <div class="controls"><button v-for="(v,i) in cases" :key="i" :aria-pressed="i===chosen" @click="chosen=i">{{v}}</button></div>
    <div aria-live="polite">
      <div class="note">传入 {{key(c.key)}}{{c.cascade?'，级联注意力开启':''}}</div>
      <div class="pair wide">
        <div v-for="m in ['FULL','PIECEWISE']" :key="m">
          <strong>{{m}}{{m==='FULL'&&c.cascade?'（跳过）':''}}</strong>
          <div v-if="!c.ready">空</div>
          <template v-else><div v-for="k in dispatch.keys[m]" :key="k[0]" :class="{chip:m===c.mode&&k[0]===c.used[0]}">{{key(k)}}</div></template>
        </div>
      </div>
      <div class="result"><strong>{{c.mode}}</strong> · {{reason[chosen]}}</div>
    </div>
  </div>
  <figcaption>七次查询取自同一份 vLLM 0.11.2 分派记录。级联开关在批次描述之外传递。</figcaption>
</figure>
</template>
