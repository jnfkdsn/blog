<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const n=ref(6),h=ref(4),once=ref(true)
const fail=computed(()=>once.value&&n.value>h.value)
</script>
<template>
 <Diagram title="计划 B 最早会在哪一列缺少输入？">
  <div class="switches">行宽<button v-for="x in [4,6]" :key="x" :aria-pressed="n===x" @click="n=x">{{x}}</button>
    <button :aria-pressed="once" @click="once=!once">只准读一次</button>
  </div>
  <label>保留 {{h}} 格<input type="range" min="0" max="4" v-model.number="h"></label>
  <div class="sub">假如已经读过整行，第二遍的来源如下</div>
  <div class="boxes" :style="{'--cols':n}">
   <div v-for="j in n" :key="j" class="node" :class="{alert:fail&&j===h+1,now:j<=h,faint:fail&&j>h+1}">{{j-1}}<span class="sub">{{j<=h?'已存':!fail?'重算':j===h+1?'缺失':'停止'}}</span></div>
  </div>
  <div class="note" aria-live="polite">{{fail?'会在下标 '+h+' 访问已消费的输入。入口应拒绝，实际读取零次。':'能从现有来源取得每一项。实际读取 '+(2*n-h)+' 次。'}}</div>
  <span class="sub">图允许逐格推演。随书原型只交付 0 和 4 两档计划。</span>
 </Diagram>
</template>
