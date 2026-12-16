<script setup>
import {ref, computed} from 'vue'
const i=ref(2), j=ref(0)
const rad=Math.PI/6
const tip=(t,r)=>[116+r*Math.cos(t*rad),104-r*Math.sin(t*rad)]
const dot=computed(()=>Math.sin((i.value-j.value)*rad))
const markers=computed(()=>[
  {n:'Q',t:i.value,cls:'var(--teal)',label:tip(i.value,89)},
  {n:'K',t:j.value+3,cls:'var(--blue)',label:tip(j.value+3,89)}
])
function select(a,b){i.value=a;j.value=b}
</script>
<template>
  <figure class="lm-fig phase">
    <div class="choices">
      <button type="button" @click="select(2,0)">初始</button>
      <button type="button" @click="select(5,3)">一起移三格</button>
      <button type="button" @click="select(5,0)">只移查询</button>
    </div>
    <div class="band phases">
      <svg width="290" viewBox="0 0 232 210" role="img" :aria-label="'查询方向'+i*30+'度，键方向'+(90+j*30)+'度'">
        <circle cx="116" cy="104" r="71" stroke="var(--edge)" fill="none"/>
        <path d="M31 104H201 M116 19V189" stroke="var(--edge)" fill="none"/>
        <circle v-for="n in 12" :key="n" :cx="tip(n,71)[0]" :cy="tip(n,71)[1]" r="2" fill="var(--quiet)"/>
        <g v-for="p in markers" :key="p.n" :stroke="p.cls" :fill="p.cls">
          <g :transform="'translate(116 104) rotate('+(-30*p.t)+')'">
            <path d="M0 0H71" :stroke-width="p.n==='K'?2.4:3.3" :stroke-dasharray="p.n==='K'?'5 3':'none'"/>
            <path d="M71 0L62 4V-4Z"/>
          </g>
          <text v-if="p.n==='Q'||(i-j-3)%12!==0" :x="p.label[0]" :y="p.label[1]+5" font-size="15" stroke="none" text-anchor="middle">{{(i-j-3)%12===0?'Q,K':p.n}}</text>
        </g>
      </svg>
      <div class="knobs">
        <label>查询 i <input type="range" min="0" max="9" v-model.number="i"> {{i}}</label>
        <label>键 j <input type="range" min="0" max="9" v-model.number="j"> {{j}}</label>
        <div class="angles">Q {{i*30}}°　 K {{90+j*30}}°</div>
        <div class="answer" aria-live="polite">j − i = {{j-i}}<br>点积 {{Math.abs(dot)<1e-8?'0.0000':dot.toFixed(4)}}</div>
      </div>
    </div>
    <figcaption>两个单位向量，每格逆时针转 30°。虚线是键，实线是查询。图中只比较几何关系，暂不施加因果掩码。</figcaption>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.phases{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px}
.knobs{flex:1;min-width:185px}
.knobs input {width:10px}
.angles{margin-top:.6em;color:var(--quiet)}
</style>
