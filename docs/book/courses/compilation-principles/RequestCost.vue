<script setup>
import {ref,computed} from 'vue'
import Panel from './StorageFigure.vue'

const sequence=ref('AABB'),capacity=ref(1),pin=ref(false)
const trace=computed(()=>{
  let cache=[],sum=0
  return [...sequence.value].map(key=>{
    let action, time
    if (key==='-' || !capacity.value) {
      action='通用'; time=11
    } else if (cache.includes(key)) {
      cache=cache.filter(x=>x!==key)
      cache.push(key)
      action='命中'; time=5
    } else if (cache.length===capacity.value && pin.value) {
      action='通用'; time=11
    } else {
      if (cache.length===capacity.value) cache.shift()
      cache.push(key)
      action='编译'; time=13
    }
    sum+=time
    return {key,action,time,sum,cache:cache.join(' ')||'空'}
  })
})
const diff=computed(()=>10*sequence.value.length-trace.value[trace.value.length-1].sum)
</script>

<template>
  <Panel>
    <div class="controls">请求
      <button v-for="seq in ['AABB','ABAB','AA---','AAAA']" :key="seq" :aria-pressed="sequence===seq" @click="sequence=seq">{{seq}}</button>
    </div>
    <div class="controls">专版容量
      <button v-for="n in [1,2]" :key="n" :aria-pressed="capacity===n" @click="capacity=n">{{n}}</button>
    </div>
    <div class="controls">已满时
      <button v-for="mode in [false,true]" :key="String(mode)" :aria-pressed="pin===mode" @click="pin=mode">{{mode?'保留旧版':'替换旧版'}}</button>
    </div>
    <div class="grid costs">
      <span>请求</span><span>动作</span><span>缓存</span><span>本次</span><span>累计</span>
      <template v-for="(step,i) in trace" :key="i">
        <span>{{step.key}}</span><span :class="{selected:step.action==='命中',warning:step.action==='编译'}">{{step.action}}</span>
        <span>{{step.cache}}</span><span>{{step.time}}</span><span>{{step.sum}}</span>
      </template>
    </div>
    <div class="note" aria-live="polite">只用通用版共 {{sequence.length*10}}，当前方案<b>{{diff>0?'省 '+diff:diff<0?'多花 '+(-diff):'恰好打平'}}</b>。</div>
    <figcaption>缓存从空开始，每步列出调用后的内容，最近使用的在右。编译含当次执行。短横线表示只能用通用版的请求。</figcaption>
  </Panel>
</template>
<style scoped>
.costs{grid-template-columns:1fr 1.2fr 1.2fr 1fr 1fr}
</style>
