<script setup>
import { ref,computed } from 'vue'
import warm from '../../../../../examples/inference-optimization/results/capture/warm.json'
import ops from '../../../../../examples/inference-optimization/results/capture/transfers.json'
import './panels.css'
const cases=[['step','Python 取编号'],['gap','主动断开 + where'],['on_tensor','完整 where'],['control','完整 cond']]
const i=ref(3), flag=ref(0)
function read(k){
 const tag=cases[k][0]+flag.value
 const calls=ops[tag], copy=calls.find(e=>e.copies.length), wait=calls.find(e=>e.api.includes('Synchronize'))
 return {...warm.data.records[tag],tag,copy,wait,bytes:copy?copy.copies[0][1]:0,kernels:calls.flatMap(e=>e.kernels).length}
}
const active=computed(()=>read(i.value))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">同一个返回值，四种提交方式</div>
  <div class="controls"><button v-for="(v,k) in ['继续 · 7','停止 · 11']" :key="k" :aria-pressed="flag===k" @click="flag=k">{{v}}</button></div>
  <div class="line note"><span>实现</span><span>顶层调用</span><span>内核数</span><span>回传</span></div>
  <button class="line select" v-for="([id,label],k) of cases" :key="id" :aria-pressed="i===k" @click="i=k">
   <b>{{label}}</b><span>{{read(k).run.length}}</span><span>{{read(k).kernels}}</span><span>{{read(k).bytes}} B</span>
  </button>
  <div class="result" aria-live="polite"><b>{{active.tag}}</b>　图 {{active.run.join(' → ')}}，返回 [{{active.returned.join(', ')}}]。<br>
   <template v-if="active.copy">关联号 {{active.copy.id}} 回传 {{active.bytes}} 字节，{{active.wait.id}} 等待流完成。</template>
   <template v-else>本区间没有记录到设备回传或主机流同步。</template>
  </div>
 </div>
 <figcaption>选中一行查看 API 关联号。一次顶层调用可以执行嵌套分支，也可以提交多个内核。图编号在同一种实现中使用。</figcaption>
</figure>
</template>
<style scoped>
.line{display:grid;grid-template-columns:1.8fr 1fr .9fr .8fr;text-align:center;align-items:center;gap:4px;width:100%}
.line>:first-child{text-align:left}.select{margin:4px 0}
</style>
