<script setup>
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const t=ref(2)
const recent=ref(true)
const actions=['第一次写完','第二次分配','第二次写完']
const rows=computed(()=>{
 if(!recent.value)return [['S*','p、q', t.value===2?'null, a, b':'null, a']]
 if(t.value===0)return [['S!','p、q','a']]
 return [['S*','q','a'],['S!','p',t.value===1?'null':'b']]
})
</script>
<template>
<StudyFigure label="两次分配之后，q 还能找到哪一行">
  <div class="controls">
    <button :aria-pressed="!recent" @click="recent=false">只按分配点</button>
    <button :aria-pressed="recent" @click="recent=true">分出最近对象</button>
  </div>
  <div class="controls">
    <button v-for="(a,i) in actions" :key="a" :aria-pressed="t===i" @click="t=i">{{a}}</button>
  </div>
  <div aria-live="polite">
    <div class="line"><span>引用</span><span>堆行</span><span>字段候选</span></div>
    <div v-for="r in rows" :key="r[0]" class="sheet line" :class="{active:r[1].includes('q')}">
      <b>{{ r[1] }} →</b><strong class="mono">{{r[0]}}</strong><span>{{r[2]}}</span>
    </div>
    <div class="hint">着色处是 q 所指的行。每个新对象初值为 null。</div>
    <b>通过 q 读取</b>　{{rows[0][2]}}<br>
    {{recent?(t===0?'目前只有一个对象。':t===1?'q 随旧对象改名，p 指向新行。':'强更新只替换 S! 的内容。'):'摘要对象每次写入都保留旧候选。'}}
  </div>
</StudyFigure>
</template>
<style scoped>
.line{display:grid;grid-template-columns:1fr 1fr 1.35fr;align-items:center;text-align:center;margin-top:6px}
</style>
