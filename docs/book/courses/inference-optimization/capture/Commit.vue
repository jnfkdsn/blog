<script setup>
import {computed,ref} from 'vue'
import report from '../../../../../examples/inference-optimization/results/capture/effects.json'
import './panels.css'
const data=report.data.export
const modes=['只取答案','传递新状态','写回原缓冲']
const mode=ref(0)
const pool=computed(()=>[data.old,data.new,data.copied][mode.value])
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">函数式图已经返回新状态和 11，谁能读到新值？</div>
  <div class="controls"><button v-for="(name,i) in modes" :key="name" :aria-pressed="mode===i" @click="mode=i">{{name}}</button></div>
  <div class="canvas">
   <div class="meter">传给下一次的 V　[{{ pool.slice(4).join(', ') }}]</div>
   <div class="meter">原存储中的 V　[{{ (mode===2 ? data.copied : data.old).slice(4).join(', ') }}]</div>
   <div class="pair">
    <div :class="{lit:mode>0}">下次从输入取 V[2]<br><b>{{pool[6]}}</b></div>
    <div :class="{lit:mode===2}">旧别名读取 V[2]<br><b>{{(mode===2 ? data.copied : data.old)[6]}}</b></div>
   </div>
  </div>
  <div class="result" aria-live="polite">{{['本次返回值不受影响。新状态没有交给任何后继。','依次接收新状态的消费者能继续，保留原存储引用的消费者仍读到 6。','原先的存储也已更新，两处读数一致。'][mode]}}</div>
 </div>
 <figcaption>根据导出实验记录的输入、状态输出和写回结果推演三种调用方式。旧别名一直指向调用前的存储。</figcaption>
</figure>
</template>
