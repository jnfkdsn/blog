<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const n=ref(4),index=ref(2)
const sequence=computed(()=>{
 const rows=[],slots=['空','空']
 function tick(name,info){rows.push({name,info,slots:[...slots]})}
 slots[0]='提交 0'
 tick('装入首段','只提交了第 0 段。此刻还没有证明任何数据可以读。')
 for(let j=0;j<n.value;j++){
   const a=j%2,b=1-a
   if(j+1<n.value){
    slots[b]='提交 '+(j+1)
    tick('预取下一段','槽 '+b+' 可以安全写入。当前段 '+j+' 的拷贝也可能仍在进行。')
   }
   slots[a]='读取 '+j
   tick('wait_group '+Number(j+1<n.value)+' 与块同步',j+1<n.value?'当前段已可读。另一槽的拷贝允许尚未完成。':'已无下一段可提交，必须等完最后一组。')
   slots[a]='可覆盖'
   tick('消费后同步','所有读者都已取走第 '+j+' 段，槽 '+a+' 的存储可以复用。')
 }
 return rows
})
const cur=computed(()=>sequence.value[index.value])
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">两个缓冲槽的使用次序<span class="label">每段推进 16 项 K</span></div>
<div class="options"><button v-for="d in [1,2,4]" @click="n=d;index=0" :aria-pressed="n===d">{{d}} 段</button></div>
<div class="metrics"><span v-for="(state,i) in cur.slots" :class="{read:state.includes('读'),send:state.includes('提交')}">槽 {{i}}<b>{{state}}</b></span></div>
<div class="line"><span>{{index+1}} / {{sequence.length}}</span><input aria-label="流水步骤" type="range" min="0" :max="sequence.length-1" v-model.number="index"></div>
<div class="options"><button :disabled="!index" @click="index--">上一步</button><button :disabled="index===sequence.length-1" @click="index++">下一步</button><button @click="index=sequence.length-2">末次等待</button></div>
<div class="answer" aria-live="polite"><b>{{cur.name}}</b><br>{{cur.info}}</div>
</div><figcaption>图中记录程序能保证的状态。已提交的拷贝可能提早完成。步骤间距不代表真实持续时间。</figcaption></figure>
</template>
<style scoped>.ker .metrics .read{background:var(--tile)}.ker .metrics .send{background:var(--vp-c-warning-soft)}button:disabled{opacity:.45}</style>
