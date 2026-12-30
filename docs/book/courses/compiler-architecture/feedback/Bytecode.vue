<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const which=ref(2)
const functions=[
 ['score',[[4,'Ldar a0'],[14,'CallUndefinedReceiver2'],[19,'Star0'],[25,'JumpLoop → 4']]],
 ['step',[[14,'Ldar a0'],[46,'StaCurrentContextSlot'],[55,'GetKeyedProperty'],[59,'CallProperty1']]]
]
const keys=[['score',25],['score',14],['step',55]]
const notes=['回到 4 的边上出现了 OSR 入口。25 属于进入优化代码时的记录。','外帧停在调用点，返回后还需要把结果存到 r0。','内帧继续取表项。46 的写入已发生，59 的调用尚待执行。']
</script>
<template>
  <Diagram title="把三处偏移放回各自的字节码数组">
    <div class="switches">
      <button v-for="(label,j) in ['进入 · 25','外帧 · 14','内帧 · 55']" :key="label" :aria-pressed="which===j" @click="which=j">{{label}}</button>
    </div>
    <div class="sub">只列部分指令。每个偏移都从本函数开头算起。</div>
    <div class="boxes listings">
      <div v-for="[fn,ops] in functions" :key="fn">
        <strong>{{fn}}</strong>
        <div class="inst mono" v-for="[offset,name] in ops" :key="offset" :class="{mark:keys[which][0]===fn&&keys[which][1]===offset}">
          <span>{{offset}}</span><span>{{name}}</span>
        </div>
      </div>
    </div>
    <div class="note" aria-live="polite">{{notes[which]}}</div>
  </Diagram>
</template>
<style scoped>
.inst { display:grid; grid-template-columns: 2em 1fr; text-align:left; padding:4px; }
.inst span { min-width:0; }
@media (max-width:730px) { .listings { --cols:1; } }
</style>
