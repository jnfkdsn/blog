<script setup>
import {computed, ref} from 'vue'
const words=['甲红','乙蓝','丙绿','·','·','·','·','问甲']
const mode=ref(3), depth=ref(3), width=ref(3)
const names=['固定窗口','递推','因果卷积','扩张卷积','自注意力']
const x=i=>19+i*40
const graph=computed(()=>{
  const rows=mode.value===3?Math.min(depth.value,3):mode.value===2?depth.value:1
  const y=i=>22+(rows-i)*40
  const nodes=[], edges=[]
  let reach=new Set([7])
  const add=(i,j,l,m)=>edges.push({x1:x(i),y1:y(l),x2:x(j),y2:y(m)})
  for(let l=rows;l>=1;l--){
    const lower=new Set()
    if(mode.value===1)reach=new Set(words.keys())
    for(const i of reach){
      nodes.push({x:x(i),y:y(l),last:l===rows&&i===7})
      let sources=[i]
      if(mode.value===1&&i>0)add(i-1,i,l,l)
      if(mode.value===0||mode.value===4)sources=[...words.keys()].slice(mode.value===0?8-width.value:0)
      if(mode.value===2||mode.value===3)sources.push(i-(mode.value===2?1:2**(l-1)))
      for(const j of sources)if(j>=0){lower.add(j);add(j,i,l-1,l)}
    }
    reach=lower
  }
  return {nodes,edges,reach,height:y(0)+46,bottom:y(0)}
})
</script>

<template>
  <figure class="lm-fig paths">
    <div class="choices">
      <button type="button" v-for="(name,i) in names" :key="name" :aria-pressed="mode===i" @click="mode=i">{{name}}</button>
    </div>
    <label v-if="mode===0">窗口宽度 <input type="range" min="1" max="8" v-model.number="width"> {{width}}</label>
    <label v-if="mode===2||mode===3">卷积层数 <input type="range" min="1" :max="mode===3?3:7" :value="mode===3?Math.min(depth,3):depth" @input="depth=Number($event.target.value)"> {{mode===3?Math.min(depth,3):depth}}</label>
    <svg width="460" :viewBox="'0 0 318 '+graph.height" role="img" :aria-label="names[mode]+'中影响位置 7 的输入有 '+graph.reach.size+' 个'">
      <line v-for="(e,i) in graph.edges" :key="i" v-bind="e" stroke="var(--teal)" opacity=".68" stroke-width="1.4"/>
      <circle v-for="(p,i) in graph.nodes" :key="'p'+i" :cx="p.x" :cy="p.y" :r="p.last?10:6" :fill="p.last?'var(--blue)':'var(--teal)'"/>
      <text :x="x(7)" y="26" font-size="12" fill="var(--panel)" text-anchor="middle">7</text>
      <g v-for="(word,i) in words" :key="word+i" :transform="'translate('+x(i)+' '+graph.bottom+')'">
        <rect x="-18" y="-13" width="36" height="26" rx="5" fill="var(--panel)" :stroke="graph.reach.has(i)?'var(--teal)':'var(--edge)'"/>
        <text text-anchor="middle" y="5" font-size="14" :fill="graph.reach.has(i)?'var(--teal)':'var(--quiet)'">{{word}}</text>
        <text text-anchor="middle" y="32" font-size="13" fill="var(--quiet)">{{i}}</text>
      </g>
    </svg>
    <div class="answer" aria-live="polite">能到达位置 7 的输入有 {{graph.reach.size}} 个，{{graph.reach.has(0)?'包括':'不包括'}}「甲红」。</div>
    <figcaption>由下向上读，递推还沿上排从左向右传递。只画与位置 7 有关的路径。连线表示允许读取，实际影响由参数决定。</figcaption>
  </figure>
</template>

<style src="./figures.css"></style>
