<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const sw=ref(false),wait=ref(1)
const states=computed(()=>['F','D','X',...Array(wait.value+1).fill('M'),'W'])
const spans=computed(()=>{
 const last=states.value.length-1
 return [['PC',0,last],['IR',1,last],['A',2,2],['B',2,sw.value?last:-1],['下一 PC',2,last],['地址',3,sw.value?last:last-1],['读回值',last,sw.value?-1:last]]
})
</script>
<template>
<figure class="ckt">
 <div class="bar"><button :aria-pressed="!sw" @click="sw=false">加载</button><button :aria-pressed="sw" @click="sw=true">存储</button><label>多等 {{wait}} 拍<input v-model.number="wait" type="range" min="0" max="3"></label></div>
 <div class="grid" :style="{gridTemplateColumns:'4.4em repeat('+states.length+',1fr)'}">
  <b>沿前</b><b v-for="(name,j) in states" :key="j">{{name}}</b>
  <template v-for="([name,lo,hi]) in spans" :key="name">
   <span>{{name}}</span>
   <span v-for="(s,k) in states" :key="k" class="slot" :class="{hot:k>=lo&&k<=hi}">{{k===hi?'●':k>=lo&&k<=hi?'━':''}}</span>
  </template>
 </div>
 <div class="small" style="margin-top:12px">● 最后一次需要旧值的沿。着色表示需要保留，空白不要求清零。地址行按执行所需标出，另作提交记录时加载也保留地址到 W。</div>
 <div class="answer">{{sw?'B 从 D 末保存到 W，包含全部 '+(wait+1)+' 个 M 拍。':'M 成功后才有读回值，下一拍就要用它写寄存器。'}}</div>
</figure>
</template>
<style scoped>.slot{border-radius:3px;background:var(--vp-c-bg);font-size:12px;display:grid;place-items:center}.slot.hot{background:var(--tint);border-bottom:2px solid var(--sel)}</style>
