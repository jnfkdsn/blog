<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const keep = ref(false)
const plan = ref(0)
const options = [
 {label:'单输出库', path:['乘法 + 偏置 + 激活','写 Y'], accesses:1},
 {label:'分开执行',path:['乘法 → 写 C','读 C → 偏置 + 激活 → 写 Y'],accesses:3},
 {label:'双输出融合',path:['乘法 → 写 C','沿用累加结果 → 偏置 + 激活 → 写 Y'],accesses:2}
]
const selected=computed(()=>options[plan.value])
const valid=computed(()=>!keep.value || plan.value!==0)
</script>
<template>
<Panel title="给同一片区域换一个调用者">
  <div class="switches"><button :aria-pressed="!keep" @click="keep=false">只取 Y</button><button :aria-pressed="keep" @click="keep=true">取 C 和 Y</button></div>
  <span class="sub">假设区域外不重算，三种实现均满足数值要求。每个结果占 16 字节。</span>
  <div class="switches"><button v-for="(s,i) in options" :key="i" :aria-pressed="plan===i" @click="plan=i">{{s.label}}</button></div>
  <div aria-live="polite">
    <div class="line"><div v-for="s in selected.path" class="node" :key="s">{{s}}</div></div>
    <div class="row"><span>区域所需</span><b>{{keep?'C、Y':'Y'}}</b></div>
    <div class="row"><span>实际写出</span><b>{{plan===0?'Y':'C、Y'}}</b></div>
    <div class="note">{{valid?'可交付。结果数组的逻辑读写共 '+16*selected.accesses+' 字节。':'缺少乘积 C。单输出库不能独自替换这片区域。'}}</div>
  </div>
</Panel>
</template>
