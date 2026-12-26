<script setup>
import { computed, ref } from 'vue'
import '../gpu/panels.css'

const small = ref(true), m = ref(4)
function choose(value) {
  small.value = value
  m.value = value ? 4 : 164
}
const x = computed(() => {
  const [L,r,c,v,p] = small.value ? [9,6,4,3,2] : [4096,512,128,128,64]
  const cross = d => (L*r*d/(r*d+L*(r-d))).toFixed(2)
  const routes = ['键和值','只恢复键','只恢复值','都不恢复'].map((name,i) => {
    const a = m.value
    const k = i<2 ? L*r*c+a*L*c : a*r*c+a*L*r
    const t = i%2===0 ? L*r*v+a*L*v : a*r*v+a*L*r
    return {name,k,t,y:k+t+a*L*p}
  })
  const totals = routes.map(row => row.y)
  return {L,r,c,v,p,ck:cross(c),cv:cross(v),min:Math.min(...totals),max:Math.max(...totals),routes}
})
</script>
<template>
<figure class="ker frontier">
<div class="panel">
  <div class="top">每头乘加量<span class="label">共用一份旧前缀</span></div>
  <div class="options">
    <button :aria-pressed="small" @click="choose(true)">异宽键值</button>
    <button :aria-pressed="!small" @click="choose(false)">V2-Lite 宽度</button>
  </div>
  <div class="note">旧区 {{ x.L }} 行，潜向量 {{ x.r }} 维，键 {{ x.c }}、值 {{ x.v }}、位置 {{ x.p }} 维</div>
  <label class="line">查询 {{ m }} 行<input type="range" min="1" :max="small?9:256" v-model.number="m"></label>
  <div class="bars" v-for="item in x.routes" :key="item.name">
    <div class="line"><b>{{ item.name }}</b><span :class="{num:item.y===x.min}">{{ item.y===x.min?'最少　':'' }}{{ item.y.toLocaleString('en-US') }}</span></div>
    <div class="bar"><i :style="{width:100*item.k/x.max+'%'}"></i><i :style="{width:100*item.t/x.max+'%'}"></i><i :style="{width:100*(item.y-item.k-item.t)/x.max+'%'}"></i></div>
  </div>
  <div class="note">每条从左到右为内容键、值、位置项。</div>
  <div class="answer" aria-live="polite">键侧交点 {{ x.ck }} 行，值侧交点 {{ x.cv }} 行。{{ small?'将行数从 3 调到 6，观察先恢复哪一侧。':'两项交点重合，两条混合路径的总量相等。' }}</div>
</div>
<figcaption>横条以当前最费乘加的组合为满宽。切换行数时按数字比较总量。所有恢复结果只生成一次，不含时间预测。</figcaption>
</figure>
</template>
<style scoped>
.bars{margin:.7em 0}.bar{display:flex;height:13px;background:var(--vp-c-bg-soft);border-radius:4px;overflow:hidden}.bar i{background:var(--ac)}.bar i+i{background:#bc822e}.bar i+i+i{background:#8898b7}
</style>
