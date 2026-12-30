<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const mapped=ref(false), stage=ref(1)
const safe=computed(()=>stage.value>=(mapped.value?2:1))
</script>
<template>
  <Diagram title="主机分支已经算出 Q，何时可以覆盖 H">
    <div class="switches">
      <button v-for="(s,i) in ['先独立上传','设备直接读主机']" :key="s" :aria-pressed="mapped===!!i" @click="mapped=!!i">{{s}}</button>
    </div>
    <div class="switches">
      <button v-for="(s,i) in ['刚提交',mapped?'内核进行中':'上传已完成','内核已完成']" :key="s" :aria-pressed="stage===i" @click="stage=i">{{s}}</button>
    </div>
    <div class="row"><b>主机 H</b><span>原值 3　拟写入 Q = 4</span></div>
    <div class="row"><b>设备读者</b><span>{{mapped?'乘法直接从 H 读 3':stage===0?'复制尚可能读取 H':'乘法从设备副本读 3'}}</span></div>
    <div class="row"><b>最后访问</b><span>{{mapped?'设备乘法对主机 H 的读取':'上传对主机 H 的读取'}}{{safe?'已经结束':'尚无完成保证'}}</span></div>
    <div :class="['note',{alert:!safe}]" aria-live="polite">{{safe?'可以覆盖主机 H。设备分支仍用 3 乘 2，结果为 6。':'需要继续等待。现在覆盖会让写与可能的读取失去先后保证。'}}</div>
  </Diagram>
</template>
