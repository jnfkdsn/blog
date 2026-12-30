<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const flags=ref([false,false,false])
const trans=ref(true)
const id=computed(()=>flags.value.map(Number).join(''))
const step=computed(()=>trans.value?(flags.value[1]?1:4):(flags.value[1]?3:1))
</script>
<template>
 <Diagram title="一份 3 × 4 的 C，固定消费者的第一个点积">
  <div class="switches">
    <button v-for="(v,i) in ['P 打包 W','L 按列存 C','F 四列累加']" :key="v" :aria-pressed="flags[i]" @click="flags[i]=!flags[i]">{{v}}</button>
  </div>
  <div class="switches">消费者
   <button v-for="b in [true,false]" :key="String(b)" :aria-pressed="b===trans" @click="trans=b">{{b?'转置 C 再乘 V':'直接用 C 乘 V'}}</button>
  </div>
  <span>按逻辑坐标排列，格内为存储下标</span>
  <div class="boxes" style="--cols:4">
    <template v-for="i in 3" :key="i"><div v-for="j in 4" :key="j" class="node" :class="{now:trans?j===1:i===1}">{{flags[1]?(j-1)*3+i-1:(i-1)*4+j-1}}</div></template>
  </div>
  <div class="note" aria-live="polite">配置 {{id}}，高亮项的步长为 {{step}}。第一段{{flags[0]?'先打包权重':'直接读取权重'}}，{{flags[2]?'一起求四个点积':'依次求一个点积'}}。只有 L 会改变 C 的地址。</div>
 </Diagram>
</template>
