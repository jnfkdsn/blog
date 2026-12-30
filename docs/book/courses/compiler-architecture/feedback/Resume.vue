<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const i=ref(2)
const data=[['A',2,true],['A',2,false],['B',3,true],['B',3,false],['A',2,false]]
</script>
<template>
  <Diagram title="逐次查看五次调用的记录">
    <div class="switches">
      <button v-for="([r],j) in data" :key="j" :aria-pressed="i===j" @click="i=j">x={{j}} · {{r}}</button>
    </div>
    <div aria-live="polite">
      <div class="line">
        <div class="node">{{i===0?'编译并调用':'调用'}} G1<span class="sub">交出 {{2*i+1}}</span></div>
        <span class="arrow">→</span>
        <div class="node">宿主写出 {{2*i+1}}<span class="sub">返回 {{data[i][0]}}</span></div>
        <span class="arrow">→</span>
        <div class="node" :class="{now:data[i][2]}">{{data[i][2]?'编译并调用':'调用'}} G{{data[i][1]}}<span class="sub">得到 {{(2*i+1)*(data[i][0]==='A'?1:3)+10}}</span></div>
      </div>
      <div class="row"><strong>已写出</strong><span>{{[1,3,5,7,9].slice(0,i+1).join('　')}}</span></div>
      <div class="note">{{['两个区域各自第一次编译。','输入变了，两个区域都复用。','已经写出 5。只为余下的计算编译 G3。','再次遇到 B，复用 G3。','又能使用为 A 编译的 G2。'][i]}}</div>
    </div>
  </Diagram>
</template>
