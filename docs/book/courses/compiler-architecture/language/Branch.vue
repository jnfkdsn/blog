<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const pick=ref(0)
const x=computed(()=>[[2,3],[-2,-3],[0,3]][pick.value])
const pred=computed(()=>x.value[0]>0)
</script>
<template>
<Panel title="沿首元素找到 case 选中的区域">
  <div class="switches"><button v-for="(v,i) in ['[2, 3]','[−2, −3]','[0, 3]']" :key="i" :aria-pressed="pick===i" @click="pick=i">{{v}}</button></div>
  <div aria-live="polite">
    <div class="row"><span>比较</span><strong>{{x[0]}} &gt; 0　→　{{pred?'真':'假'}}　→　编号 {{Number(pred)}}</strong></div>
    <div class="line">
      <div v-for="(name,i) in ['−x','x + 1']" :key="i" class="node" :class="{now:i===Number(pred)}">
        区域 {{i}}　{{name}}<span class="sub">{{i===Number(pred)?'本次选中':'未选中'}}</span>
      </div>
    </div>
    <div class="note">输出 [{{x.map(a=>pred?a+1:-a).join(', ')}}]。两个分量共用一个条件。</div>
  </div>
</Panel>
</template>
