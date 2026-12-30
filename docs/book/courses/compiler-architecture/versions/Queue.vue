<script setup>
import { ref, computed } from 'vue'
import Diagram from '../planning/Diagram.vue'
const gap = ref(4)
const mode = ref(3)
const names = ['通用 G','提前 R','提前 E','阻塞 E','后台 E']
const visits = computed(()=>{
  let end=0
  return [5,5,5,7,4,5].map((m,i)=>{
    const a=i*gap.value, s=Math.max(end,a)
    const w=mode.value===3 && i===0 ? 10 : 0
    const tag=mode.value===1?'R':m===5 && (mode.value===2 || mode.value===3 || (mode.value===4 && s>=10))?'E':'G'
    end=s+w+({R:4,E:2,G:6})[tag]
    return {a,s,w,tag,end,m}
  })
})
const extent=computed(()=>Math.max(36,5*gap.value+6,visits.value[5].end))
const bar=(a,b)=>({left:(100*a/extent.value)+'%',width:(100*(b-a)/extent.value)+'%'})
</script>
<template>
  <Diagram title="六次请求，每条横线都从时刻 0 起算">
    <div class="switches">
      <button v-for="(name,i) in names" :key="i" :aria-pressed="mode===i" @click="mode=i">{{name}}</button>
    </div>
    <label>到达间隔 {{gap}}<input type="range" min="0" max="8" step="1" v-model.number="gap" /></label>
    <div class="keys sub"><span>排队</span><span>等编译</span><span>执行</span></div>
    <div class="lane sub"><span>批量</span><div class="scale"><span>0</span><span>{{extent/2}}</span><span>{{extent}}</span></div><span>完成</span></div>
    <div class="lane" v-for="(v,i) in visits" :key="i">
      <span>{{v.m}} · {{v.tag}}</span>
      <div class="axis" :aria-label="'到达 '+v.a+'，开始处理 '+v.s+'，阻塞 '+v.w">
        <i :style="bar(v.a,v.s)" />
        <i :style="bar(v.s,v.s+v.w)" />
        <i :style="bar(v.s+v.w,v.end)" />
      </div>
      <span>{{v.end}}</span>
    </div>
    <div class="sub">{{['已有通用版。','上线前编译 R 花 8。','上线前编译 E 花 10。','首个请求等待编译，时刻 10 发布。','后台从 0 编到 10，在 10 及以后开始处理的五行请求可用。'][mode]}}</div>
    <div class="note" aria-live="polite">末次完成 {{visits[5].end}}，响应之和 {{visits.reduce((sum,v)=>sum+v.end-v.a,0)}}。其中排队共 {{visits.reduce((sum,v)=>sum+v.s-v.a,0)}}，直接等编译共 {{visits[0].w}}。</div>
  </Diagram>
</template>
<style scoped>
.lane {display:grid; grid-template-columns:3rem 1fr 2.2rem; align-items:center; font-size:.86rem; margin:6px 0;}
.lane > :last-child {text-align:right;}
.axis {position:relative; height:14px; background:var(--vp-c-bg);}
.axis::after {position:absolute; content:''; left:50%; height:100%; border-left:1px dashed var(--art-line);}
.axis i {height:100%; position:absolute;}
.axis i:first-child,.keys span:first-child:before {background:var(--vp-c-text-3);}
.axis i:nth-child(2),.keys span:nth-child(2):before {background:var(--vp-c-warning-1);}
.axis i:last-child,.keys span:last-child:before {background:var(--art-accent);}
.scale,.keys {display:flex; justify-content:space-between;}
.keys {justify-content:flex-start;gap:15px; margin-top:10px;}
.keys span:before {content:'';display:inline-block;width:.75rem;height:.65rem;margin-right:4px;}
.note {margin-top:9px;}
</style>
