<script setup>
import {ref, computed} from 'vue'
const row=ref(1), extra=ref(false), huge=ref(false)
const weights=[1,3,12]
const values=computed(()=>[2,10,huge.value?1000000:90])
const sum=computed(()=>weights.slice(0,row.value+1).reduce((a,b)=>a+b,extra.value?1:0))
const output=computed(()=>weights.slice(0,row.value+1).reduce((n,w,i)=>n+w*values.value[i],0)/sum.value)
const fmt=x=>Number(x.toFixed(5)).toString()
</script>

<template>
  <figure class="lm-fig score-lab">
    <div class="choices">
      <button type="button" v-for="i in [0,1,2,-1]" :key="i" :aria-pressed="row===i" @click="row=i">{{i<0?'全遮住':'位置 '+i}}</button>
    </div>
    <div class="band">
      <div class="term cap"><span>键列</span><span>指数</span><span>权重</span><span>值</span></div>
      <div v-for="(w,i) in weights" :key="i" class="term" :class="{muted:i>row}">
        <span>{{i}}</span><span>{{i>row?'遮住':w}}</span>
        <div>{{i>row?'0':w+' / '+sum}}<span class="linebar"><i :style="{width:(i>row?0:100*w/sum)+'%'}"></i></span></div>
        <span>{{values[i]}}</span>
      </div>
      <div v-if="extra" class="term"><span>另加</span><span>1</span><div>1 / {{sum}}<span class="linebar"><i :style="{width:(100/sum)+'%'}"></i></span></div><span>0</span></div>
    </div>
    <label><input type="checkbox" v-model="huge">把第 2 列的值改成一百万</label>
    <label><input type="checkbox" v-model="extra">另加一个分数为 0、值为 0 的候选</label>
    <div class="answer" aria-live="polite">分母为 {{sum}}，{{sum?'输出为 '+fmt(output):'普通 softmax 无法归一化'}}</div>
    <figcaption>三行使用同一个查询。选择一行只改变可见范围。指数列写的是各项参与分母求和的数。</figcaption>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.term{display:grid;grid-template-columns:1fr 1fr 1.65fr 1.65fr;gap:3px;text-align:center;align-items:center;font-size:14px;padding:6px 0}
.cap,.muted{color:var(--quiet);font-size:13px}
.cap{border-bottom:1px solid var(--edge)}
.term:not(.muted) .linebar i{background:var(--teal)}
.term span:last-child{text-align:right}
@media(max-width:390px){.term{font-size:13px}}
</style>
