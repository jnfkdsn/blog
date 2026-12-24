<script setup>
import {computed,ref} from 'vue'
import '../recovery/trace.css'
const opening=ref('?('),token=ref(')]')
const rows=computed(()=>{
  const initial={'[(': ['])'],'((':['))'],'?(':['))','])']}[opening.value]
  return initial.map(s=>{
    const seq=[s]
    for(const ch of token.value){
      const v=seq.at(-1)
      seq.push(v==null?null:ch==='('?v+')':v.endsWith(ch)?v.slice(0,-1):null)
    }
    return seq
  })
})
function label(v){return v==null?'失败':v===''?'空栈':v}
const result=computed(()=>rows.value.some(r=>r.at(-1)==='')?'可以结束':rows.value.some(r=>r.at(-1)!=null)?'还需关闭括号':'没有存活的解释')
</script>
<template>
<figure class="restore-fig">
  <strong>一次读入两个字节，哪些解释能走完</strong>
  <div class="opts">已有前缀<button v-for="s in ['[(','((','?(']" :key="s" @click="opening=s" :aria-pressed="opening===s">{{s}}</button></div>
  <div class="opts">试读词元<button v-for="x in [')]',')(']" :key="x" @click="token=x" :aria-pressed="token===x">{{x}}</button></div>
  <div class="cells"><span>起点</span><span v-for="(c,i) in token" :key="i">读 {{c}}</span></div>
  <div aria-live="polite">
    <div v-for="row in rows" :key="row[0]" class="cells stack"><span v-for="(v,i) in row" :key="i" :class="v==null?'gold':v===''?'teal':'blue'">{{label(v)}}</span></div>
    <div class="note">{{result}}</div>
  </div>
  <figcaption>每行是一种解释，单元格从左到右写出栈底到栈顶。切换词元时，总是从原前缀重新试读。这里尚未施加长度限制。</figcaption>
</figure>
</template>
<style scoped>
.stack,.opts button {font-family:var(--vp-font-family-mono);font-size:1rem}
</style>
