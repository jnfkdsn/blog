<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const p=ref(1)
const mode=ref(0)
const plans=[
[['alloc c','_',''],['dot a w c','C',''],['alloc y','C','_'],['post c b y','C','Y'],['return c y','C','Y']],
[['alloc c','_',''],['dot a w c','C',''],['post! c b','Y',''],['return c','Y','']],
[['alloc c','_',''],['alloc y','_','_'],['post c b y','_','_']]]
const names={C:'乘积 C',Y:'激活 Y','_':'有空间，未初始化','':'未占用'}
const seq=computed(()=>plans[mode.value])
const state=computed(()=>seq.value[p.value-1] || ['入口','',''])
const error=computed(()=>mode.value===2 && p.value===3)
const end=computed(()=>!error.value && p.value===seq.value.length)
</script>

<template>
  <Panel title="沿指令观察槽，不把有空间当成有数值">
    <div class="switches"><button v-for="(n,i) in ['双输出','只交付 Y','漏掉乘法']" :aria-pressed="mode===i" :key="n" @click="mode=i;p=1">{{n}}</button></div>
    <div class="rail"><button :disabled="p===0" @click="p--">上一步</button><button :disabled="p===seq.length" @click="p++">下一步</button><span class="sub">已尝试 {{p}} / {{seq.length}}</span></div>
    <div class="node mono" :class="{alert:error}">{{state[0]}}</div>
    <div class="boxes">
      <div class="node" v-for="(s,i) in ['c','y']" :key="s" :class="{now:['C','Y'].includes(state[i+1]),alert:error && !i}">
        {{s}}<div>{{ names[state[i+1]] }}</div><span class="sub">{{state[i+1] ? end?'交给调用者':'本次执行独占':'—'}}</span>
      </div>
    </div>
    <div class="note" aria-live="polite">{{error?'读取 c 时缺少 C，验证器拒绝这一步。':end?'执行结束。按槽内的内容标记核对交付值。':'下一条 pc '+p+'　'+seq[p][0]}}</div>
  </Panel>
</template>
