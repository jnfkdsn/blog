<script setup>
import {ref,computed} from 'vue'
import data from './samples.js'
import '../circuits/circuit.css'
const time=ref(11)
const {traffic,cycles}=data.evict
const saved=cycles.find(r=>r.access?.kind==='W').t
const [first,clean,evict,again]=traffic.map(x=>x.cycle)
const row=computed(()=>cycles.find(c=>c.t===time.value))
const slot=computed(()=>time.value<first?'空':time.value<saved?'A · 3':time.value<clean?'A · 42，脏':time.value<evict?'A · 42，净':time.value<again?'B · 7':'A · 42，净')
const marks=[first,saved,clean,evict,again]
</script>
<template>
<figure class="ckt evict">
  <div class="top">第 {{time}} 拍末 <small>只看第 0 组和两个首字</small></div>
  <div class="bar"><button :disabled="time===4" @click="time--">前一拍</button><input aria-label="选择时钟拍" type="range" min="4" max="31" v-model.number="time"><button :disabled="time===31" @click="time++">后一拍</button></div>
  <div class="grid">
    <div>缓存行</div><div class="tile hot">{{slot}}</div>
    <div>下层内存</div><div class="tile">A · {{time>=clean?42:3}}　B · 7</div>
    <div>程序中的 A</div><div class="tile" :class="{hot:time>=saved&&time<clean}">{{time>=saved?42:3}}</div>
  </div>
  <div class="answer" aria-live="polite">
    M　<template v-if="row.action==='store-port'">加载等 W 提交写入</template><template v-else>{{row.tx===null?'无端口活动':'事务 '+row.tx+(row.response?' 收到回应':' 等待回应')}}</template><br>
    W　{{row.access?(row.access.kind==='W'?'提交写入 ':'提交加载 ')+row.access.value:'无数据访问提交'}}
  </div>
  <p class="small">跳到一次传输或更新完成的时刻</p>
  <div class="bar"><button v-for="(t,i) in marks" :key="t" @click="time=t" :aria-pressed="t===time">{{t}} · {{['填入 A','写 A','写回 A','填入 B','重读 A'][i]}}</button></div>
</figure>
</template>
<style scoped>.evict .grid{grid-template-columns:1fr 1.4fr;align-items:center}.evict .tile{font-family:inherit}.evict p{margin:10px 0}</style>
