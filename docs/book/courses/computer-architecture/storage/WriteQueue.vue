<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
const capacity=ref(4), reuse=ref(true)
const trace=computed(()=>{
  const rows=[]
  let held=0, next=1
  for(let t=1;t<=9;t++){
    const send=t%3===0 && held>0
    const admit=held<capacity.value || (send && reuse.value)
    const before=held
    held+=Number(admit)-Number(send)
    rows.push({t,send,admit,before,held,next})
    if(admit) next++
  }
  return rows
})
const first=computed(()=>trace.value.find(r=>!r.admit))
</script>
<template>
<figure class="ckt queue">
  <div class="top">写缓冲的前九拍 <span class="small">每三拍送走一笔</span></div>
  <div class="bar">
    <label>容量 {{capacity}} <input type="range" min="1" max="7" v-model.number="capacity" /></label>
    <label><input type="checkbox" v-model="reuse" /> 空位可在同拍复用</label>
  </div>
  <div class="grid">
    <span>拍</span><span>拍初</span><span>送走</span><span>写请求</span><span>拍末</span>
    <template v-for="r in trace" :key="r.t">
      <span>{{r.t}}</span><span>{{r.before}}</span><span>{{r.send?1:0}}</span>
      <span :class="{hot:!r.admit}">{{r.next}} · {{r.admit?'接纳':'等'}}</span>
      <span class="level"><i v-for="j in capacity" :key="j" :class="{full:j<=r.held}"></i><b>{{r.held}}</b></span>
    </template>
  </div>
  <div class="answer" aria-live="polite">
    <template v-if="first">第 {{first.t}} 拍首次等待。写请求 {{first.next}} 要保留到获准为止。</template>
    <template v-else>九笔都按时进入。</template>
    九拍内接纳 {{trace.filter(r=>r.admit).length}} 笔，送走 {{trace.filter(r=>r.send).length}} 笔。
  </div>
</figure>
</template>
<style scoped>
.queue .grid{grid-template-columns: .45fr .65fr .65fr 1.15fr 1.35fr;align-items:center;font-size:13px}
.queue .level{display:flex;align-items:center;gap:2px}
.queue .level i{flex:1;height:12px;border:1px solid var(--wire);border-radius:2px}
.queue .level .full{background:var(--sel)}
.queue .level b{margin-left:3px}
</style>
