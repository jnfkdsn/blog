<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const mode=ref(1)
const row=ref(0)
const cells=computed(()=>mode.value===2?[0,0,0,1,2,2]:[0,0,2,0,1,2])
const offsets=computed(()=>[0,1,2].map(j=>mode.value?j*2+row.value:row.value*3+j))
const values=computed(()=>offsets.value.map(i=>cells.value[i]))
</script>
<template>
 <Diagram title="同一个入口参数，按哪条公式读？">
  <div class="switches">
   <button v-for="(x,i) in ['旧实现','直接转交','先转布局']" :key="x" :aria-pressed="mode===i" @click="mode=i">{{x}}</button>
  </div>
  <div class="switches">
   <button v-for="i in [0,1]" :key="i" :aria-pressed="row===i" @click="row=i">第 {{i+1}} 行</button>
  </div>
  <span>{{mode===2?'包装后的临时数组':'旧客户端给出的数组'}}</span>
  <div class="boxes" style="--cols:6">
   <div v-for="(x,i) in cells" :key="i" class="node" :class="{now:offsets.includes(i)}"><span class="sub">+{{i}}</span>{{x}}</div>
  </div>
  <div class="row"><strong>读取下标</strong><span>{{mode?'2j + i':'3i + j'}}　→　{{offsets.join('、')}}</span></div>
  <div class="note" aria-live="polite">取得 [{{values.join(', ')}}]。{{mode===1?'地址都在数组内，读到的分数却变了。':'与调用者给出的这一行相同。'}}</div>
 </Diagram>
</template>
